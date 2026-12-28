// vulkan_ops.cpp - lowering of non-convolution operators and copy commands.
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

void VkBackend::emit_copy(const Node& nd, const CopyRun& r) {
    const long long total = r.outer * r.count;
    if (total <= 0) return;
    const VkDeviceSize es = esz();
    // a channel-slice Split has no buffer of its own, so a Concat reading it reads the source
    VkBuffer sbuf = tensor_buf_[(size_t)r.src], dbuf = tensor_buf_[(size_t)r.dst];
    int64_t sbase = r.src_base, dbase = r.dst_base;
    int64_t sview = 0, dview = 0;
    if (resolve_view(r.src, sbuf, sview)) sbase += sview;
    if (resolve_view(r.dst, dbuf, dview)) dbase += dview;
    // Every run is one contiguous block per outer item, so a buffer-to-buffer copy is a
    // candidate; whether the transfer engine or the gather shader wins is shape dependent
    // (many small channel copies favour neither universally), so keep a force switch.
    static const bool buffer_copy = [] {
        const char* v = getenv("YOLO_VK_COPY");
        return !(v && std::string(v) == "shader");
    }();
    const bool direct = buffer_copy && (sbase * es) % 4 == 0 && (dbase * es) % 4 == 0 &&
                        (r.src_stride * es) % 4 == 0 && (r.dst_stride * es) % 4 == 0 && (r.count * es) % 4 == 0;
    if (direct) {
        // One transfer command carries every sample's range. Emitting a command per channel made
        // Concat/Split cost more than the convolutions on a fast GPU (README 4.26).
        const int64_t per_cmd = 4096;
        for (int64_t q0 = 0; q0 < r.outer; q0 += per_cmd) {
            const int64_t q1 = std::min<int64_t>(r.outer, q0 + per_cmd);
            Cmd& c = new_cmd(S_COPY, nd.name);
            c.gx = 0;  // transfer, not a dispatch
            c.csrc = sbuf;
            c.cdst = dbuf;
            c.regions.reserve((size_t)(q1 - q0));
            for (int64_t q = q0; q < q1; q++) {
                VkBufferCopy bc{};
                bc.srcOffset = (VkDeviceSize)(sbase + q * r.src_stride) * es;
                bc.dstOffset = (VkDeviceSize)(dbase + q * r.dst_stride) * es;
                bc.size = (VkDeviceSize)r.count * es;
                c.regions.push_back(bc);
            }
            c.reads = {c.csrc};
            c.writes = {c.cdst};
        }
        return;
    }
    Cmd& c = new_cmd(S_COPY, nd.name);
    c.gx = (uint32_t)std::min<long long>((total + 255) / 256, 65535);
    // copy_blk.comp walks outer x axis x inner, with the same stride on both sides of a
    // contiguous block; CopyRun already did the axis/offset bookkeeping for us.
    c.push[0] = (int)r.outer;
    c.push[1] = (int)r.axis;
    c.push[2] = (int)r.inner;
    c.push[3] = (int)sbase;
    c.push[4] = (int)dbase;
    c.push[5] = (int)r.inner;
    c.push[6] = (int)r.inner;
    c.push[7] = (int)r.src_stride;
    c.push[8] = (int)r.dst_stride;
    c.push[9] = (int)total;
    write_ds(c.ds, {sbuf, dbuf});
}

void VkBackend::lower(const Node& nd, int ni) {
    const ShId elem2_sh = elem2_threads_ == 128 ? S_ELEM2_128
                            : (elem2_threads_ == 512 ? S_ELEM2_512 : S_ELEM2);
    const long long elem2_per_wg = (long long)elem2_threads_ * 4;
    auto bind = [&](int tid, VkBuffer& buf, int64_t& off) {
        buf = tensor_buf_[(size_t)tid];
        off = 0;
        resolve_view(tid, buf, off);
    };
    switch (nd.op) {
        case Op::Conv: lower_conv(nd, ni); break;
        case Op::Silu: {
            const long long n = D(nd.out[0]).elems();
            Cmd& c = new_cmd(S_ELEM1, nd.name);
            c.gx = (uint32_t)std::min<long long>((n + 255) / 256, 65535);
            c.push[0] = (int)n;
            c.push[1] = 0;
            c.push[2] = 0;
            c.push[3] = 0;
            c.push[5] = scalar_elem_ ? 1 : 0;
            write_ds(c.ds, {tensor_buf_[(size_t)nd.in[0]], tensor_buf_[(size_t)nd.out[0]]});
            break;
        }
        case Op::Sigmoid: {
            const long long n = D(nd.out[0]).elems();
            Cmd& c = new_cmd(S_ELEM1, nd.name);
            c.gx = (uint32_t)std::min<long long>((n + 255) / 256, 65535);
            c.push[0] = (int)n;
            c.push[1] = 1;
            c.push[5] = scalar_elem_ ? 1 : 0;
            write_ds(c.ds, {tensor_buf_[(size_t)nd.in[0]], tensor_buf_[(size_t)nd.out[0]]});
            break;
        }
        case Op::Mul: {
            const long long n = D(nd.out[0]).elems();
            if (nd.in.size() == 2) {
                VkBuffer ab, bb, yb; int64_t ao, bo, yo;
                bind(nd.in[0], ab, ao);
                bind(nd.in[1], bb, bo);
                bind(nd.out[0], yb, yo);
                Cmd& c = new_cmd(elem2_sh, nd.name);
                c.gx = (uint32_t)std::min<long long>((n + elem2_per_wg - 1) / elem2_per_wg, 65535);
                c.push[0] = (int)n;
                c.push[1] = 2;
                c.push[2] = (int)ao;
                c.push[3] = (int)yo;
                c.push[4] = (int)bo;
                c.push[5] = scalar_elem_ ? 1 : 0;
                write_ds(c.ds, {ab, bb, yb});
            } else {
                Cmd& c = new_cmd(S_ELEM1, nd.name);
                c.gx = (uint32_t)std::min<long long>((n + 255) / 256, 65535);
                c.push[0] = (int)n;
                c.push[1] = 2;
                c.push[5] = scalar_elem_ ? 1 : 0;
                int bits;
                const float s = nd.scale;
                std::memcpy(&bits, &s, 4);
                c.push[4] = bits;
                write_ds(c.ds, {tensor_buf_[(size_t)nd.in[0]], tensor_buf_[(size_t)nd.out[0]]});
            }
            break;
        }
        case Op::Add:
        case Op::Sub:
        case Op::Div: {
            VkBuffer ab, bb, yb; int64_t ao, bo, yo;
            bind(nd.in[0], ab, ao);
            bind(nd.in[1], bb, bo);
            bind(nd.out[0], yb, yo);
            const long long n = D(nd.out[0]).elems();
            Cmd& c = new_cmd(elem2_sh, nd.name);
            c.gx = (uint32_t)std::min<long long>((n + elem2_per_wg - 1) / elem2_per_wg, 65535);
            c.push[0] = (int)n;
            c.push[1] = nd.op == Op::Add ? 0 : (nd.op == Op::Sub ? 1 : 3);
            c.push[2] = (int)ao;
            c.push[3] = (int)yo;
            c.push[4] = (int)bo;
            c.push[5] = scalar_elem_ ? 1 : 0;
            write_ds(c.ds, {ab, bb, yb});
            break;
        }
        case Op::MaxPool: {
            const auto chain = fused_maxpool_chain_.find(ni);
            if (chain != fused_maxpool_chain_.end()) {
                lower_maxpool_chain(nd, chain->second);
                break;
            }
            const TensorDesc in = D(nd.in[0]), od = D(nd.out[0]);
            const long long total = (long long)od.c * od.h * od.w;
            const bool vec4 = maxpool_vec4_ && (total % 4 == 0) && (od.w % 4 == 0);
            Cmd& c = new_cmd(vec4 ? S_MAXPOOL_VEC4 : S_MAXPOOL, nd.name);
            c.gx = (uint32_t)std::min<long long>(((vec4 ? total / 4 : total) + 255) / 256, 65535);
            c.push[0] = in.h;
            c.push[1] = in.w;
            c.push[2] = od.h;
            c.push[3] = od.w;
            c.push[4] = od.c;
            c.push[5] = nd.k;
            c.push[6] = nd.s;
            c.push[7] = nd.p;
            c.push[10] = (int)total;
            write_ds(c.ds, {tensor_buf_[(size_t)nd.in[0]], tensor_buf_[(size_t)nd.out[0]]});
            break;
        }
        case Op::Upsample: {
            if (virtual_upsample_.count(nd.out[0])) break;
            const TensorDesc in = D(nd.in[0]), od = D(nd.out[0]);
            const long long total = (long long)od.c * od.h * od.w;
            const bool vec4 = upsample_vec4_ && (total % 4 == 0) && (od.w % 4 == 0);
            Cmd& c = new_cmd(vec4 ? S_UPSAMPLE_VEC4 : S_UPSAMPLE, nd.name);
            c.gx = (uint32_t)std::min<long long>(((vec4 ? total / 4 : total) + 255) / 256, 65535);
            c.push[0] = in.h;
            c.push[1] = in.w;
            c.push[2] = od.h;
            c.push[3] = od.w;
            c.push[4] = od.c;
            c.push[7] = (int)total;
            write_ds(c.ds, {tensor_buf_[(size_t)nd.in[0]], tensor_buf_[(size_t)nd.out[0]]});
            break;
        }
        case Op::Concat: {
            // aliased concats are read straight out of their inputs by the consumer conv
            if (!cat_base_.count(nd.out[0]))
                for (const CopyRun& r : concat_runs(*model_, nd, hints_)) emit_copy(nd, r);
            break;
        }
        case Op::Split: {
            for (const CopyRun& r : split_runs(*model_, nd))
                if (!view_.count(r.dst)) emit_copy(nd, r);  // aliased outputs need no copy
            break;
        }
        case Op::Reshape: {
            const long long n = D(nd.out[0]).elems();
            Cmd& c = new_cmd(S_ELEM1, nd.name);
            c.gx = 0;
            c.csrc = tensor_buf_[(size_t)nd.in[0]];
            c.cdst = tensor_buf_[(size_t)nd.out[0]];
            int64_t soff = 0, doff = 0;
            resolve_view(nd.in[0], c.csrc, soff);
            resolve_view(nd.out[0], c.cdst, doff);
            c.csrc_off = (VkDeviceSize)soff * esz();
            c.cdst_off = (VkDeviceSize)doff * esz();
            c.cbytes = (VkDeviceSize)n * esz();
            c.reads = {c.csrc};
            c.writes = {c.cdst};
            break;
        }
        case Op::Transpose: {
            const TensorDesc in = D(nd.in[0]), od = D(nd.out[0]);
            const int dims[4] = {in.n, in.c, in.h, in.w};
            long long istride[4] = {1, 1, 1, 1};
            for (int i = 2; i >= 0; i--) istride[i] = istride[i + 1] * dims[i + 1];
            const int perm[4] = {nd.sizes[0], nd.sizes[1], nd.sizes[2], nd.sizes[3]};
            const long long total = od.elems();
            VkBuffer xb, yb; int64_t xo, yo;
            bind(nd.in[0], xb, xo);
            bind(nd.out[0], yb, yo);
            Cmd& c = new_cmd(S_TRANSPOSE, nd.name);
            c.gx = (uint32_t)std::min<long long>((total + 255) / 256, 65535);
            c.push[0] = od.n;
            c.push[1] = od.c;
            c.push[2] = od.h;
            c.push[3] = od.w;
            c.push[4] = od.c * od.h * od.w;
            c.push[5] = od.h * od.w;
            c.push[6] = od.w;
            c.push[7] = 1;
            c.push[8] = (int)istride[perm[0]];
            c.push[9] = (int)istride[perm[1]];
            c.push[10] = (int)istride[perm[2]];
            c.push[11] = (int)istride[perm[3]];
            c.push[12] = (int)xo;
            c.push[13] = (int)yo;
            c.push[14] = (int)total;
            write_ds(c.ds, {xb, yb});
            break;
        }
        case Op::Softmax: {
            const TensorDesc od = D(nd.out[0]);
            const int W = od.w;
            const long long rows = od.elems() / std::max(1, W);
            Cmd& c = new_cmd(softmax_subgroup_ && probe_.subgroup_arithmetic ? S_SOFTMAX_SG : S_SOFTMAX, nd.name);
            c.gx = (uint32_t)std::min<long long>(rows, 65535);
            c.push[0] = W;
            c.push[1] = (int)rows;
            write_ds(c.ds, {tensor_buf_[(size_t)nd.in[0]], tensor_buf_[(size_t)nd.out[0]]});
            break;
        }
        case Op::MatMul: lower_matmul(nd, ni); break;
        case Op::Identity: break;
    }
}

void VkBackend::lower_matmul(const Node& nd, int ni) {
    const TensorDesc da = D(nd.in[0]), db = D(nd.in[1]), dc = D(nd.out[0]);
    const int batch = da.n * da.c, M = da.h, K = da.w, N = db.w;
    const auto tb = transpose_matmul_b_.find(ni);
    const bool transposed_b = tb != transpose_matmul_b_.end();
    const int tile = transposed_b ? 32 : matmul_tile_;
    const ShId mm = transposed_b ? S_MATMUL32_TB
                                : (tile == 32 ? (fp16_ && matmul_half_shared_ ? S_MATMUL32_HS : S_MATMUL32) : S_MATMUL);
    Cmd& c = new_cmd(mm, nd.name);
    c.gx = (uint32_t)((N + tile - 1) / tile);
    c.gy = (uint32_t)((M + tile - 1) / tile);
    c.gz = (uint32_t)batch;
    c.push[0] = M;
    c.push[1] = N;
    c.push[2] = K;
    VkBuffer ab, bb, cb; int64_t ao = 0, bo = 0, co = 0;
    const int btid = transposed_b ? tb->second : nd.in[1];
    ab = tensor_buf_[(size_t)nd.in[0]];
    bb = tensor_buf_[(size_t)btid];
    cb = tensor_buf_[(size_t)nd.out[0]];
    resolve_view(nd.in[0], ab, ao);
    resolve_view(btid, bb, bo);
    resolve_view(nd.out[0], cb, co);
    c.push[3] = (int)ao;
    c.push[4] = (int)bo;
    c.push[5] = (int)co;
    if (transposed_b) write_ds(c.ds, {ab, bb, bb, cb}, 3);
    else write_ds(c.ds, {ab, bb, cb});
    (void)dc;
}

void VkBackend::lower_maxpool_chain(const Node& nd, const std::vector<int>& outputs) {
    const TensorDesc in = D(nd.in[0]), od = D(nd.out[0]);
    VkBuffer xbuf = tensor_buf_[(size_t)nd.in[0]];
    int64_t xoff = 0;
    resolve_view(nd.in[0], xbuf, xoff);

    VkBuffer ybuf[4] = {dummy_, dummy_, dummy_, dummy_};
    int64_t yoff[4] = {0, 0, 0, 0};
    for (size_t i = 0; i < outputs.size(); i++) {
        ybuf[i] = tensor_buf_[(size_t)outputs[i]];
        resolve_view(outputs[i], ybuf[i], yoff[i]);
    }

    const ShId sh = maxpool_chain_threads_ == 64 ? S_MAXPOOL_CHAIN_64
                         : (maxpool_chain_threads_ == 128 ? S_MAXPOOL_CHAIN_128 : S_MAXPOOL_CHAIN_256);
    Cmd& c = new_cmd(sh, nd.name);
    c.gx = (uint32_t)std::min<long long>(od.c, 65535);
    c.push[0] = in.h;
    c.push[1] = in.w;
    c.push[2] = od.h;
    c.push[3] = od.w;
    c.push[4] = nd.k;
    c.push[5] = nd.s;
    c.push[6] = nd.p;
    c.push[7] = (int)xoff;
    c.push[8] = (int)outputs.size();
    for (int i = 0; i < 4; i++) c.push[9 + i] = (int)yoff[i];
    write_ds(c.ds, {xbuf, ybuf[0], ybuf[1], ybuf[2], ybuf[3]}, 4);
    c.reads.clear();
    c.reads.push_back(xbuf);
    c.writes.clear();
    for (size_t i = 0; i < outputs.size(); i++) c.writes.push_back(ybuf[i]);
}

// ---------------------------------------------------------------- lowering
Cmd& VkBackend::new_cmd(ShId id, const std::string& label) {
    cmds_.emplace_back();
    Cmd& c = cmds_.back();
    c.sh = id;
    c.label = label;
    c.node = cur_node_;
    c.pipe = pipeline(id);
    c.ds = alloc_ds();
    cur_cmd_ = &c;
    return c;
}


}  // namespace yolo
