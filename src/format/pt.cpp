// pt.cpp - torch .pt (zip + pickle) tensor loader.
#include "format/pt.h"

#include <cstring>
#include <map>

namespace yolo {

void PtFile::load(const std::string& path) {
    zip_.open(path);
    std::string pkl;
    for (auto& e : zip_.entries()) {
        if (e.name.size() >= 8 && e.name.compare(e.name.size() - 8, 8, "data.pkl") == 0) { pkl = e.name; break; }
    }
    if (pkl.empty()) fail("no data.pkl in " + path + " (not a torch zip archive)");
    auto bytes = zip_.read(pkl);
    root_ = pickle_load(bytes);
    if (!root_ || root_->kind != PValue::DICT) fail("unexpected .pt root object: " + ptype_name(root_));

    const P* m = pdict_get(root_, "model");
    if (!m || !*m) fail(".pt has no 'model' entry");
    model_ = *m;

    // storages live next to data.pkl: <dir>/data/<id>
    std::string dir = pkl.substr(0, pkl.size() - 8);  // strip "data.pkl"
    // collect all storage ids referenced by tensors
    std::map<int64_t, std::string> wanted;  // id -> dtype
    std::vector<const PValue*> queue{root_.get()};
    while (!queue.empty()) {
        const PValue* v = queue.back();
        queue.pop_back();
        if (!v) continue;
        if (v->kind == PValue::TENSOR && v->storage && v->storage->kind == PValue::STORAGE) {
            wanted[v->storage->storage_id] = v->storage->s;
        }
        for (auto& it : v->items) queue.push_back(it.get());
        for (auto& kv : v->map) { queue.push_back(kv.first.get()); queue.push_back(kv.second.get()); }
        if (v->state) queue.push_back(v->state.get());
        if (v->params) queue.push_back(v->params.get());
        if (v->storage) queue.push_back(v->storage.get());
    }
    storages_.resize(wanted.empty() ? 0 : (size_t)(wanted.rbegin()->first + 1));
    for (auto& kv : wanted) {
        std::string name = dir + "data/" + std::to_string(kv.first);
        if (!zip_.has(name)) fail("missing tensor storage " + name);
        PtStorage st;
        st.bytes = zip_.read(name);
        st.dtype = kv.second;
        int64_t esz = (st.dtype == "HalfStorage") ? 2 : (st.dtype == "FloatStorage" ? 4 : (st.dtype == "LongStorage" ? 8 : 4));
        st.numel = (int64_t)(st.bytes.size() / (size_t)esz);
        storages_[(size_t)kv.first] = std::move(st);
    }
}

std::vector<float> PtFile::tensor_f32(const P& t) const {
    if (!t || t->kind != PValue::TENSOR) fail("not a tensor: " + ptype_name(t));
    const int64_t sid = t->storage ? t->storage->storage_id : -1;
    if (sid < 0 || (size_t)sid >= storages_.size()) fail("tensor storage out of range");
    const PtStorage& st = storages_[(size_t)sid];
    const int64_t esz = (st.dtype == "HalfStorage") ? 2 : (st.dtype == "FloatStorage" ? 4 : (st.dtype == "LongStorage" ? 8 : 4));

    // total elements & contiguous materialization
    int64_t total = 1;
    for (auto s : t->sizes) total *= s;
    std::vector<float> out((size_t)total, 0.f);
    auto elem = [&](int64_t idx) -> float {
        const int64_t e = t->offset + idx;
        if (e < 0 || e >= st.numel) fail(strfmt("tensor index %lld out of storage range (numel %lld, dtype %s, offset %lld, bytes %zu)", (long long)e, (long long)st.numel, st.dtype.c_str(), (long long)t->offset, st.bytes.size()));
        const uint8_t* p = st.bytes.data() + (size_t)e * (size_t)esz;
        if (st.dtype == "HalfStorage") { uint16_t h; std::memcpy(&h, p, 2); return fp16_to_fp32(h); }
        if (st.dtype == "FloatStorage") { float f; std::memcpy(&f, p, 4); return f; }
        if (st.dtype == "LongStorage") { int64_t v; std::memcpy(&v, p, 8); return (float)v; }
        if (st.dtype == "IntStorage") { int32_t v; std::memcpy(&v, p, 4); return (float)v; }
        return 0.f;
    };
    if (t->strides.empty() || t->sizes.size() == 1) {
        for (int64_t j = 0; j < total; j++) out[(size_t)j] = elem(j);
        return out;
    }
    // general strided copy (C-order output)
    const int nd = (int)t->sizes.size();
    std::vector<int64_t> idx((size_t)nd, 0);
    for (int64_t lin = 0; lin < total; lin++) {
        int64_t src = t->offset;
        for (int d = 0; d < nd; d++) src += idx[(size_t)d] * t->strides[(size_t)d];
        out[(size_t)lin] = elem(src - t->offset);
        for (int d = nd - 1; d >= 0; d--) {
            if (++idx[(size_t)d] < t->sizes[(size_t)d]) break;
            idx[(size_t)d] = 0;
        }
    }
    return out;
}

}  // namespace yolo
