// model_builder.h - build the logical IR from a torch .pt module tree.
#pragma once
#include "yolo/graph.h"

namespace yolo {

class PtFile;

void build_model_from_pt(const PtFile& pt, Model& model, int imgsz, bool dump_graph);

}  // namespace yolo
