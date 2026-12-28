// optimize.h - optional layout hints produced by graph passes and consumed by backends.
//
// The IR itself stays a pure logical graph; fusion hints live here and are only applied by
// backends that opt in during prepare().
#pragma once
#include "yolo/graph.h"

#include <vector>

namespace yolo {

struct PlanHints {
    struct ConvSink {
        int conv_out = -1;     // tensor id produced by the Conv
        int target_tid = -1;   // Concat tensor the Conv writes into
        int channel_offset = 0;
    };
    struct ConcatSkip {
        int concat_out = -1;   // tensor id produced by the Concat
        std::vector<int> inputs;  // indices of inputs written in place by their producer
    };

    std::vector<ConvSink> conv_sinks;
    std::vector<ConcatSkip> concat_skips;

    const ConvSink* sink_for(int conv_out) const {
        for (const auto& s : conv_sinks)
            if (s.conv_out == conv_out) return &s;
        return nullptr;
    }
    const ConcatSkip* skip_for(int concat_out) const {
        for (const auto& s : concat_skips)
            if (s.concat_out == concat_out) return &s;
        return nullptr;
    }
    bool skips_input(int concat_out, int input_index) const {
        const ConcatSkip* s = skip_for(concat_out);
        if (!s) return false;
        for (int i : s->inputs)
            if (i == input_index) return true;
        return false;
    }
};

// Concat sink: a Conv whose only consumer is a channel-wise Concat with the same spatial
// shape may write directly into the Concat buffer at its channel offset. keep_tids are
// materialised (layer outputs / graph outputs); YOLO_SINK=0 disables the pass.
PlanHints plan_concat_sink(const Model& m, const std::vector<int>& keep_tids);

}  // namespace yolo
