// vulkan_exec.cpp - frame execution, command recording, barriers, timings and readback.
#include "backends/vulkan/vulkan_backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <utility>
#include <vector>

namespace yolo {

void VkBackend::get(int tid, float* dst) {
    // Under YOLO_VK_TIME, drain first: if the phase number collapses when the queue is already
    // idle, it was measuring GPU work still in flight from run() (i.e. a mis-attribution on the
    // host clock) rather than the readback itself - README 4.17.
    if (want_time_) vkDeviceWaitIdle(dev_);
    PhaseTimer ph(&acc_get_);
    nget_++;
    const size_t nn = (size_t)model_->D(tid).elems();
    const auto cat_it = cat_base_.find(tid);
    if (cat_it != cat_base_.end()) {
        // A Concat is represented as a list of source planes in arena_; its nominal tensor
        // region is never materialised. Gather the planes for dumps and other diagnostic
        // reads while keeping inference on the zero-copy alias path.
        const TensorDesc td = model_->D(tid);
        const size_t plane = (size_t)td.h * (size_t)td.w;
        const VkDeviceSize plane_bytes = (VkDeviceSize)plane * esz();
        std::vector<uint8_t> raw((size_t)nn * esz());
        if (uma_mem_ && arena_map_) {
            for (size_t c = 0; c < cat_it->second.size(); c++)
                std::memcpy(raw.data() + c * (size_t)plane_bytes,
                            arena_map_ + (size_t)cat_it->second[c] * esz(), (size_t)plane_bytes);
        } else {
            const VkDeviceSize total = (VkDeviceSize)nn * esz();
            if (total > stage_cap_) fail("vulkan: concat readback larger than the staging buffer");
            stage_begin();
            std::vector<VkBufferCopy> copies;
            copies.reserve(cat_it->second.size());
            for (size_t c = 0; c < cat_it->second.size(); c++) {
                VkBufferCopy bc{};
                bc.srcOffset = (VkDeviceSize)cat_it->second[c] * esz();
                bc.dstOffset = (VkDeviceSize)c * plane_bytes;
                bc.size = plane_bytes;
                copies.push_back(bc);
            }
            vkCmdCopyBuffer(cb_, arena_, stage_, (uint32_t)copies.size(), copies.data());
            stage_submit();
            std::memcpy(raw.data(), stage_map_, (size_t)total);
        }
        if (!fp16_) std::memcpy(dst, raw.data(), nn * 4);
        else half_to_float((const uint16_t*)raw.data(), dst, nn);
        return;
    }
    if (staged_ok_) {  // already copied into the staging buffer by run()
        auto it = stage_off_.find(tid);
        if (it != stage_off_.end()) {
            const size_t nn = (size_t)model_->D(tid).elems();
            const char* src = stage_map_ + it->second;
            if (!fp16_) std::memcpy(dst, src, nn * 4);
            else half_to_float((const uint16_t*)src, dst, nn);
            return;
        }
    }
    const size_t n = (size_t)model_->D(tid).elems();
    if (!fp16_) {
        download(tensor_buf_[(size_t)tid], dst, (VkDeviceSize)n * 4);
        return;
    }
    if (uma_mem_ && arena_map_) {
        const char* src = arena_map_ + tensor_off_[(size_t)tid];
        if (!fp16_) std::memcpy(dst, src, nn * 4);
        else half_to_float((const uint16_t*)src, dst, nn);
        return;
    }
    std::vector<uint16_t> h(n);
    download(tensor_buf_[(size_t)tid], h.data(), (VkDeviceSize)n * 2);
    half_to_float(h.data(), dst, n);
}

void VkBackend::record_output_copies() {
    VkDeviceSize need = 0;
    for (int t : model_->g.outputs) need = align_up(need + (VkDeviceSize)model_->D(t).elems() * esz(), 4);
    staged_ok_ = need <= stage_cap_;
    if (!staged_ok_) return;
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(cb_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0,
                         nullptr, 0, nullptr);
    VkDeviceSize off = output_stage_base_;
    stage_off_.clear();
    std::vector<VkBufferCopy> copies;
    copies.reserve(model_->g.outputs.size());
    for (int t : model_->g.outputs) {
        const VkDeviceSize bytes = (VkDeviceSize)model_->D(t).elems() * esz();
        stage_off_[t] = off;
        VkBufferCopy bc{};
        bc.srcOffset = tensor_off_[(size_t)t];
        bc.dstOffset = off;
        bc.size = bytes;
        copies.push_back(bc);
        off = align_up(off + bytes, 4);
    }
    if (!copies.empty())
        vkCmdCopyBuffer(cb_, arena_, stage_, (uint32_t)copies.size(), copies.data());
    if (uma_mem_) {
        VkMemoryBarrier hb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        hb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        hb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cb_, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &hb, 0, nullptr, 0, nullptr);
    }
}

void VkBackend::run() {
    PhaseTimer ph(&acc_run_);
    nfr_++;
    // The lowered frame is static; record it once and submit the same command buffer with a fence.
    const char* static_env = getenv("YOLO_VK_STATIC_CMDS");
    static const bool static_cmds = !static_env || std::string(static_env) != "0";
    const bool replay = static_cmds && frame_recorded_;
    VkCommandBuffer saved_cb = cb_;
    VkFence saved_fence = fence_;
    if (replay) {
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &frame_cb_;
        VK_CHECK(vkResetFences(dev_, 1, &frame_fence_));
        VK_CHECK(vkQueueSubmit(queue_, 1, &si, frame_fence_));
        VK_CHECK(vkWaitForFences(dev_, 1, &frame_fence_, VK_TRUE, UINT64_MAX));
    } else {
        if (static_cmds) {
            cb_ = frame_cb_;
            fence_ = frame_fence_;
            VK_CHECK(vkResetCommandBuffer(cb_, 0));
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            VK_CHECK(vkBeginCommandBuffer(cb_, &bi));
            stage_used_ = 0;
        } else {
            stage_begin();
        }
        if (qpool_) vkCmdResetQueryPool(cb_, qpool_, 0, (uint32_t)cmds_.size() * 2);
        if (fuse_input_ && input_stage_tid_ >= 0) {
            VkBufferCopy bc{};
            bc.srcOffset = 0;
            bc.dstOffset = 0;
            bc.size = input_stage_bytes_;
            vkCmdCopyBuffer(cb_, stage_, tensor_buf_[(size_t)input_stage_tid_], 1, &bc);
            VkBufferMemoryBarrier ib{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
            ib.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            ib.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            ib.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            ib.buffer = tensor_buf_[(size_t)input_stage_tid_];
            ib.offset = 0;
            ib.size = VK_WHOLE_SIZE;
            vkCmdPipelineBarrier(cb_, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 0, nullptr, 1, &ib, 0, nullptr);
        }
        // A barrier is only needed where a command really depends on an earlier one. The frame has
        // ~120 commands; before this, every one of them was preceded by a full barrier (README 4.26).
        std::vector<VkBuffer> dirty;    // written since the last barrier
        std::vector<VkBuffer> touched;  // read since the last barrier
        int barriers = 0;
        const bool serial_profile = qpool_ && getenv("YOLO_VK_PROFILE_SERIAL") != nullptr;
        // Diagnostic only: skipping the barriers measures the cost of the dependencies themselves
        // (the results are wrong, the timing is the ceiling for a perfectly overlapped frame).
        static const bool nosync = getenv("YOLO_VK_NOSYNC") != nullptr;
        static const bool trace_barriers = getenv("YOLO_VK_DEBUG_BARRIER") != nullptr;
        auto contains = [](const std::vector<VkBuffer>& v, VkBuffer b) {
            return b != VK_NULL_HANDLE && std::find(v.begin(), v.end(), b) != v.end();
        };

        for (size_t i = 0; i < cmds_.size(); i++) {
            const Cmd& c = cmds_[i];
            const bool is_dispatch = c.gx != 0;
            bool need_barrier = false;
            for (VkBuffer b : c.reads)
                if (contains(dirty, b)) {
                    need_barrier = true;
                    break;
                }
            for (VkBuffer b : c.writes) {
                if (contains(dirty, b) || contains(touched, b)) {  // write-after-write / write-after-read
                    need_barrier = true;
                    break;
                }
            }
            if (need_barrier) {
                // Precise barriers: only the buffers written since the last barrier have to be made
                // visible, and only to the stage that consumes them. A single global VkMemoryBarrier
                // (what this used to do) forces the driver to put the whole pipeline in between -
                // measured 100 of those per frame, ~40 us of gap per command.
                std::vector<VkBufferMemoryBarrier> bbs;
                bbs.reserve(dirty.size());
                for (VkBuffer b : dirty) {
                    VkBufferMemoryBarrier bb{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
                    bb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
                    bb.dstAccessMask = is_dispatch ? (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT)
                                                   : VK_ACCESS_TRANSFER_READ_BIT;
                    bb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    bb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                    bb.buffer = b;
                    bb.offset = 0;
                    bb.size = VK_WHOLE_SIZE;
                    bbs.push_back(bb);
                }
                if (!nosync) {
                    // YOLO_VK_STAGE_ONLY drops the memory-visibility part and keeps only the
                    // execution dependency: diagnostic for "is it the flush or the drain".
                    static const bool stage_only = getenv("YOLO_VK_STAGE_ONLY") != nullptr;
                    vkCmdPipelineBarrier(cb_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         is_dispatch ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                                                     : VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         0, 0, nullptr, stage_only ? 0u : (uint32_t)bbs.size(), bbs.data(), 0, nullptr);
                }
                dirty.clear();
                touched.clear();
                barriers++;
            }
            if (serial_profile && i > 0) {
                VkMemoryBarrier profile_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                profile_mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
                profile_mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                           VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
                vkCmdPipelineBarrier(cb_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1,
                                     &profile_mb, 0, nullptr, 0, nullptr);
            }
            if (qpool_) vkCmdWriteTimestamp(cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, qpool_, (uint32_t)i * 2);
            if (c.gx == 0) {
                if (!c.regions.empty()) {
                    vkCmdCopyBuffer(cb_, c.csrc, c.cdst, (uint32_t)c.regions.size(), c.regions.data());
                } else {
                    VkBufferCopy bc{};
                    bc.srcOffset = c.csrc_off;
                    bc.dstOffset = c.cdst_off;
                    bc.size = c.cbytes;
                    vkCmdCopyBuffer(cb_, c.csrc, c.cdst, 1, &bc);
                }
            } else {
                vkCmdBindPipeline(cb_, VK_PIPELINE_BIND_POINT_COMPUTE, c.pipe);
                vkCmdBindDescriptorSets(cb_, VK_PIPELINE_BIND_POINT_COMPUTE, playout_, 0, 1, &c.ds, 0, nullptr);
                vkCmdPushConstants(cb_, playout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, kPushInts * 4, c.push);
                vkCmdDispatch(cb_, c.gx, c.gy, c.gz);
            }
            if (qpool_) vkCmdWriteTimestamp(cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, qpool_, (uint32_t)i * 2 + 1);
            for (VkBuffer b : c.writes)
                if (!contains(dirty, b)) dirty.push_back(b);
            for (VkBuffer b : c.reads)
                if (!contains(touched, b)) touched.push_back(b);
        }
        record_output_copies();
        stage_submit();
        if (trace_barriers) {
            int dispatches = 0, copies = 0;
            for (const Cmd& c : cmds_) (c.gx ? dispatches : copies)++;
            fprintf(stderr, "vk frame: cmds=%zu (dispatch=%d copy=%d) barriers=%d\n", cmds_.size(), dispatches, copies,
                    barriers);
            // which nodes the copies belong to - each one costs a dependency point, so this is the
            // list to shrink (YOLO_VK_DEBUG_BARRIER=1)
            if (model_) {
                for (const Cmd& c : cmds_) {
                    if (c.gx) continue;
                    const std::string nm = c.node >= 0 ? model_->g.nodes[(size_t)c.node].name : std::string("-");
                    size_t bytes = 0;
                    if (!c.regions.empty()) {
                        for (const auto& r : c.regions) bytes += r.size;
                    } else {
                        bytes = (size_t)c.cbytes;
                    }
                    fprintf(stderr, "  copy %-24s %7zu bytes  regions=%zu\n", nm.c_str(), bytes, c.regions.size());
                }
            }
        }
        if (static_cmds) {
            frame_recorded_ = true;
            cb_ = saved_cb;
            fence_ = saved_fence;
        }
    }
    if (qpool_) {
        const uint32_t count = (uint32_t)cmds_.size() * 2;
        std::vector<uint64_t> ts(count, 0);
        const VkResult qr =
            vkGetQueryPoolResults(dev_, qpool_, 0, count, count * sizeof(uint64_t), ts.data(), sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT);
        if (qr == VK_SUCCESS) {
            const double period = probe_.props.limits.timestampPeriod;
            const Model& m = *model_;
            // several commands can be lowered from one node (grouped conv, concat/split
            // copies), so aggregate by node index instead of reporting per dispatch
            std::vector<double> per_node(m.g.nodes.size(), 0.0);
            for (size_t i = 0; i < cmds_.size(); i++) {
                const double ms = (double)(ts[i * 2 + 1] - ts[i * 2]) * period / 1e6;
                if (cmds_[i].node >= 0) per_node[(size_t)cmds_[i].node] += ms;
            }
            timing_sum_.resize(m.g.nodes.size(), 0.0);
            timing_count_.resize(m.g.nodes.size(), 0);
            for (size_t ni = 0; ni < m.g.nodes.size(); ni++) {
                if (per_node[ni] > 0) {
                    timing_sum_[ni] += per_node[ni];
                    timing_count_[ni]++;
                }
            }
            timings_.clear();
            for (size_t ni = 0; ni < m.g.nodes.size(); ni++) {
                if (timing_count_[ni] > 0)
                    timings_.push_back({op_name(m.g.nodes[ni].op), m.g.nodes[ni].name,
                                        timing_sum_[ni] / timing_count_[ni]});
            }
        }
    }
}

void VkBackend::set_input(int tid, const float* data) {
    PhaseTimer ph(&acc_set_);
    if (want_time_ && nfr_ > 0) {
        fprintf(stderr, "vk frame: set=%.2f run=%.2f get=%.2f ms | get calls/frame=%.1f get/call=%.2f frames=%d\n",
                acc_set_ / nfr_, acc_run_ / nfr_, acc_get_ / nfr_, (double)nget_ / nfr_,
                nget_ ? acc_get_ / nget_ : 0.0, nfr_);
        acc_set_ = acc_run_ = acc_get_ = 0;
        nfr_ = 0;
        nget_ = 0;
    }
    const size_t n = (size_t)model_->D(tid).elems();
    if (uma_mem_ && arena_map_) {
        char* dst = arena_map_ + tensor_off_[(size_t)tid];
        if (fp16_) {
            floats_to_half(data, reinterpret_cast<uint16_t*>(dst), n);
        } else {
            std::memcpy(dst, data, n * 4);
        }
        return;
    }
    if (fuse_input_ && tid == input_stage_tid_) {
        if (fp16_) {
            floats_to_half(data, reinterpret_cast<uint16_t*>(stage_map_), n);
        } else {
            std::memcpy(stage_map_, data, n * 4);
        }
        return;
    }
    stage_begin();
    if (fp16_) {
        std::vector<uint16_t> h(n);
        floats_to_half(data, h.data(), n);
        stage_push(h.data(), (VkDeviceSize)n * 2, tensor_buf_[(size_t)tid]);
    } else {
        stage_push(data, (VkDeviceSize)n * 4, tensor_buf_[(size_t)tid]);
    }
    stage_submit();
}


}  // namespace yolo
