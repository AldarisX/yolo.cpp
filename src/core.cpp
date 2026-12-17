// core.cpp - zip reader, pickle VM, torch .pt loader
#include "core.h"

#include <cstdarg>
#include <cstdlib>
#include <algorithm>

namespace yolo {

std::string strfmt(const char* fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    return std::string(buf);
}

// ================================================================ zip
static uint16_t rd16(const uint8_t* p) { return (uint16_t)(p[0] | (p[1] << 8)); }
static uint32_t rd32(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static uint64_t rd64(const uint8_t* p) { return (uint64_t)rd32(p) | ((uint64_t)rd32(p + 4) << 32); }

void Zip::open(const std::string& path) {
    path_ = path;
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) fail("cannot open " + path);
    const std::streamoff sz = f.tellg();
    f.seekg(0);
    data_.resize((size_t)sz);
    if (!f.read((char*)data_.data(), sz)) fail("read failed " + path);

    // locate end-of-central-directory
    size_t eocd = SIZE_MAX;
    const size_t lo = data_.size() > 66000 ? data_.size() - 66000 : 0;
    for (size_t i = data_.size() >= 22 ? data_.size() - 22 : 0;; i--) {
        if (rd32(&data_[i]) == 0x06054b50u) { eocd = i; break; }
        if (i == lo) break;
    }
    if (eocd == SIZE_MAX) fail("not a zip file: " + path);
    const uint32_t n = rd16(&data_[eocd + 10]);
    const uint32_t cd_size = rd32(&data_[eocd + 12]);
    const uint32_t cd_off = rd32(&data_[eocd + 16]);
    size_t p = cd_off;
    for (uint32_t k = 0; k < n; k++) {
        if (p + 46 > data_.size() || rd32(&data_[p]) != 0x02014b50u) fail("bad central directory");
        ZipEntry e;
        e.method = rd16(&data_[p + 10]);
        e.comp_size = rd32(&data_[p + 20]);
        e.uncomp_size = rd32(&data_[p + 24]);
        const uint16_t nlen = rd16(&data_[p + 28]);
        const uint16_t elen = rd16(&data_[p + 30]);
        const uint16_t clen = rd16(&data_[p + 32]);
        e.local_offset = rd32(&data_[p + 42]);
        e.name.assign((const char*)&data_[p + 46], nlen);
        entries_.push_back(std::move(e));
        p += 46 + nlen + elen + clen;
    }
    (void)cd_size;
}

bool Zip::has(const std::string& name) const { return find(name) != nullptr; }

const ZipEntry* Zip::find(const std::string& name) const {
    for (auto& e : entries_)
        if (e.name == name) return &e;
    return nullptr;
}

std::vector<uint8_t> Zip::read(const std::string& name) const {
    const ZipEntry* e = find(name);
    if (!e) fail("zip entry not found: " + name);
    if (e->method != 0)
        fail(strfmt("zip entry '%s' is compressed (method=%u); only STORED is supported", name.c_str(), e->method));
    const size_t lo = (size_t)e->local_offset;
    if (lo + 30 > data_.size() || rd32(&data_[lo]) != 0x04034b50u) fail("bad local header: " + name);
    const uint16_t nlen = rd16(&data_[lo + 26]);
    const uint16_t elen = rd16(&data_[lo + 28]);
    const size_t off = lo + 30 + nlen + elen;
    if (off + e->uncomp_size > data_.size()) fail("truncated entry: " + name);
    return std::vector<uint8_t>(data_.begin() + off, data_.begin() + off + e->uncomp_size);
}

// ================================================================ pickle
namespace {

struct Pickle {
    const uint8_t* d;
    size_t n, pos = 0;
    std::vector<P> stack;
    std::map<int64_t, P> memo;
    unsigned cur_op = 0;

    Pickle(const std::vector<uint8_t>& b) : d(b.data()), n(b.size()) {}

    uint8_t u8() { if (pos >= n) fail(strfmt("pickle: eof after op 0x%02x at %zu", cur_op, pos)); return d[pos++]; }
    uint16_t u16() { uint16_t v = (uint16_t)(d[pos] | (d[pos + 1] << 8)); pos += 2; return v; }
    uint32_t u32() { uint32_t v = rd32(d + pos); pos += 4; return v; }
    uint64_t u64() { uint64_t v = rd64(d + pos); pos += 8; return v; }
    std::string str(size_t len) { std::string s((const char*)d + pos, len); pos += len; return s; }
    std::string line() { size_t s = pos; while (pos < n && d[pos] != '\n') pos++; std::string r((const char*)d + s, pos - s); pos++; return r; }

    P make(typename PValue::Kind k) { auto v = std::make_shared<PValue>(); v->kind = k; return v; }
    P pop() { if (stack.empty()) fail(strfmt("pickle: stack underflow at %zu (op 0x%02x)", pos, cur_op)); P v = stack.back(); stack.pop_back(); return v; }
    void push(P v) { stack.push_back(std::move(v)); }

    // pop everything above the last MARK
    std::vector<P> pop_mark() {
        std::vector<P> out;
        while (!stack.empty() && stack.back() != nullptr) { out.push_back(stack.back()); stack.pop_back(); }
        if (stack.empty()) fail("pickle: missing MARK");
        stack.pop_back();  // the mark
        std::reverse(out.begin(), out.end());
        return out;
    }

    P load() {
        for (;;) {
            uint8_t op = u8(); cur_op = op;
            switch (op) {
                case 0x80: u8(); break;                 // PROTO
                case 0x95: u64(); break;               // FRAME
                case '.': return pop();                 // STOP
                case '(': stack.push_back(nullptr); break;  // MARK
                case 'N': push(make(PValue::NONE)); break;
                case 0x88: { auto v = make(PValue::BOOL); v->b = true; push(v); break; }
                case 0x89: { auto v = make(PValue::BOOL); v->b = false; push(v); break; }
                case 'J': { auto v = make(PValue::INT); v->i = (int32_t)u32(); push(v); break; }
                case 'K': { auto v = make(PValue::INT); v->i = u8(); push(v); break; }
                case 'M': { auto v = make(PValue::INT); v->i = u16(); push(v); break; }
                case 0x8a: {                            // LONG1
                    uint8_t len = u8();
                    int64_t val = 0;
                    for (int j = 0; j < len; j++) val |= (int64_t)d[pos + j] << (8 * j);
                    if (len == 8 && (d[pos + 7] & 0x80)) val = (int64_t)((uint64_t)val);
                    pos += len;
                    auto v = make(PValue::INT); v->i = val; push(v); break;
                }
                case 0x8b: {                            // LONG4
                    uint32_t len = u32();
                    int64_t val = 0;
                    for (uint32_t j = 0; j < len && j < 8; j++) val |= (int64_t)d[pos + j] << (8 * j);
                    pos += len;
                    auto v = make(PValue::INT); v->i = val; push(v); break;
                }
                case 'G': {                             // BINFLOAT (big endian)
                    uint64_t bits = 0;
                    for (int j = 0; j < 8; j++) bits = (bits << 8) | d[pos + j];
                    pos += 8;
                    double dv; std::memcpy(&dv, &bits, 8);
                    auto v = make(PValue::FLOAT); v->f = dv; push(v); break;
                }
                case 'U': { auto v = make(PValue::STR); v->s = str(u8()); push(v); break; }
                case 'T': { auto v = make(PValue::STR); v->s = str(u32()); push(v); break; }
                case 0x8c: { auto v = make(PValue::STR); v->s = str(u8()); push(v); break; }
                case 'X': { auto v = make(PValue::STR); v->s = str(u32()); push(v); break; }
                case 0x8d: { auto v = make(PValue::STR); v->s = str((size_t)u64()); push(v); break; }
                case 'C': case 0x8e: case 'B': {
                    size_t len = (op == 'C') ? u8() : (op == 'B' ? u32() : (size_t)u64());
                    auto v = make(PValue::BYTES); v->s = str(len); push(v); break;
                }
                case ')': push(make(PValue::TUPLE)); break;
                case 't': { auto v = make(PValue::TUPLE); v->items = pop_mark(); push(v); break; }
                case 0x85: { auto v = make(PValue::TUPLE); v->items.push_back(pop()); push(v); break; }
                case 0x86: { auto v = make(PValue::TUPLE); P b = pop(), a = pop(); v->items = {a, b}; push(v); break; }
                case 0x87: {
                    auto v = make(PValue::TUPLE); P c = pop(), b = pop(), a = pop();
                    v->items = {a, b, c}; push(v); break;
                }
                case ']': push(make(PValue::LIST)); break;
                case 'l': { auto v = make(PValue::LIST); v->items = pop_mark(); push(v); break; }
                case 'a': { P val = pop(); if (stack.empty()) fail("pickle: APPEND"); stack.back()->items.push_back(val); break; }
                case 'e': {
                    auto vals = pop_mark(); P lst = pop();
                    for (auto& x : vals) lst->items.push_back(x);
                    push(lst);
                    break;
                }
                case '}': push(make(PValue::DICT)); break;
                case 'd': {
                    auto vals = pop_mark(); auto v = make(PValue::DICT);
                    for (size_t j = 0; j + 1 < vals.size(); j += 2) v->map.emplace_back(vals[j], vals[j + 1]);
                    push(v); break;
                }
                case 's': { P val = pop(), key = pop(); if (stack.empty()) fail("pickle: SETITEM"); stack.back()->map.emplace_back(key, val); break; }
                case 'u': {
                    auto vals = pop_mark(); P dct = pop();
                    for (size_t j = 0; j + 1 < vals.size(); j += 2) dct->map.emplace_back(vals[j], vals[j + 1]);
                    push(dct);
                    break;
                }
                case 0x8f: push(make(PValue::LIST)); break;  // EMPTY_SET
                case 0x91: { auto v = make(PValue::LIST); v->items = pop_mark(); push(v); break; }  // FROZENSET
                case 0x90: { auto vals = pop_mark(); P s = pop(); for (auto& x : vals) s->items.push_back(x); push(s); break; }
                case 'c': {  // GLOBAL
                    std::string mod = line(), name = line();
                    auto v = make(PValue::GLOBAL); v->s = mod + "." + name; push(v); break;
                }
                case 0x93: {  // STACK_GLOBAL
                    P name = pop(), mod = pop();
                    auto v = make(PValue::GLOBAL); v->s = pstr(mod) + "." + pstr(name); push(v); break;
                }
                case 'R': {  // REDUCE
                    P args = pop(), fn = pop();
                    push(reduce(fn, args));
                    break;
                }
                case 0x81: {  // NEWOBJ
                    P args = pop(), cls = pop();
                    auto v = make(PValue::OBJ);
                    v->cls = cls->s;
                    if (args && args->kind == PValue::TUPLE) v->items = args->items;
                    push(v); break;
                }
                case 0x92: {  // NEWOBJ_EX
                    P kwargs = pop(), args = pop(), cls = pop();
                    auto v = make(PValue::OBJ);
                    v->cls = cls->s;
                    if (args && args->kind == PValue::TUPLE) v->items = args->items;
                    v->params = kwargs;
                    push(v); break;
                }
                case 'b': {  // BUILD
                    P state = pop();
                    if (stack.empty()) fail("pickle: BUILD");
                    P obj = stack.back();
                    if (obj->kind == PValue::OBJ || obj->kind == PValue::GLOBAL || obj->kind == PValue::DICT) {
                        if (state && state->kind == PValue::DICT) {
                            if (obj->kind == PValue::DICT)
                                for (auto& kv : state->map) obj->map.push_back(kv);
                            else
                                obj->state = state;
                        }
                    }
                    break;
                }
                case 'o': {  // OBJ
                    auto items = pop_mark();
                    if (items.empty()) fail("pickle: OBJ");
                    auto v = make(PValue::OBJ);
                    v->cls = items[0]->s;
                    v->items.assign(items.begin() + 1, items.end());
                    push(v); break;
                }
                case 'q': memo[u8()] = stack.back(); break;
                case 'r': memo[u32()] = stack.back(); break;
                case 'p': { std::string k = line(); memo[atoll(k.c_str())] = stack.back(); break; }
                case 0x94: memo[(int64_t)memo.size()] = stack.back(); break;
                case 'h': { int64_t k = u8(); auto it = memo.find(k); if (it == memo.end()) fail("pickle: memo miss"); push(it->second); break; }
                case 'j': { int64_t k = u32(); auto it = memo.find(k); if (it == memo.end()) fail("pickle: memo miss"); push(it->second); break; }
                case 'g': { int64_t k = atoll(line().c_str()); auto it = memo.find(k); if (it == memo.end()) fail("pickle: memo miss"); push(it->second); break; }
                case 'Q': {  // BINPERSID
                    P tup = pop();
                    push(persid(tup));
                    break;
                }
                case 'P': {  // PERSID (ascii)
                    std::string id = line();
                    fail("pickle: unsupported PERSID " + id);
                }
                case '0': pop(); break;
                case '2': stack.push_back(stack.back()); break;
                case 'I': { std::string s = line(); auto v = make(PValue::BOOL); v->b = (s != "00"); push(v); break; }
                case 'F': { std::string s = line(); auto v = make(PValue::FLOAT); v->f = atof(s.c_str()); push(v); break; }
                case 'L': { std::string s = line(); auto v = make(PValue::INT); v->i = atoll(s.c_str()); push(v); break; }
                case 0x82: { uint8_t b = u8(); auto v = make(PValue::INT); v->i = 0x40 + b; push(v); break; }
                case 0x83: { uint16_t b = u16(); auto v = make(PValue::INT); v->i = b; push(v); break; }
                case 0x84: { uint32_t b = u32(); auto v = make(PValue::INT); v->i = b; push(v); break; }
                default:
                    fail(strfmt("pickle: unsupported opcode 0x%02x at %zu", op, pos - 1));
            }
        }
    }

    P reduce(const P& fn, const P& args);
    P persid(const P& tup);
};

P Pickle::persid(const P& tup) {
    if (!tup || (tup->kind != PValue::TUPLE && tup->kind != PValue::LIST) || tup->items.size() < 5)
        fail("pickle: unexpected persistent id");
    // ("storage", dtype, key, location, numel)
    std::string tag = pstr(tup->items[0]);
    if (tag != "storage") fail("pickle: unknown persistent id tag " + tag);
    std::string dtype = ptype_name(tup->items[1]);
    const size_t dot = dtype.rfind('.');
    if (dot != std::string::npos) dtype = dtype.substr(dot + 1);
    int64_t key = pint(tup->items[2]);
    int64_t numel = pint(tup->items[4]);
    auto v = std::make_shared<PValue>();
    v->kind = PValue::STORAGE;
    v->s = dtype;
    v->storage_id = key;
    v->i = numel;
    return v;
}

P Pickle::reduce(const P& fn, const P& args) {
    std::string name = (fn && fn->kind == PValue::GLOBAL) ? fn->s : std::string();
    auto items = (args && (args->kind == PValue::TUPLE || args->kind == PValue::LIST)) ? args->items : std::vector<P>{};

    if (name == "torch._utils._rebuild_tensor_v2" || name == "torch._utils._rebuild_tensor") {
        if (items.size() < 4) fail("pickle: bad tensor rebuild");
        auto v = std::make_shared<PValue>();
        v->kind = PValue::TENSOR;
        v->storage = items[0];
        v->offset = pint(items[1]);
        if (items[2] && (items[2]->kind == PValue::TUPLE || items[2]->kind == PValue::LIST))
            for (auto& x : items[2]->items) v->sizes.push_back(pint(x));
        if (items[3] && (items[3]->kind == PValue::TUPLE || items[3]->kind == PValue::LIST))
            for (auto& x : items[3]->items) v->strides.push_back(pint(x));
        return v;
    }
    if (name == "torch._utils._rebuild_parameter" || name == "torch._utils._rebuild_parameter_with_state") {
        if (items.empty()) fail("pickle: bad parameter rebuild");
        return items[0];
    }
    if (name == "collections.OrderedDict" || name == "collections.defaultdict") {
        auto v = std::make_shared<PValue>();
        v->kind = PValue::DICT;
        if (!items.empty() && items[0] && items[0]->kind == PValue::LIST) {
            auto& lst = items[0]->items;
            for (size_t j = 0; j + 1 < lst.size(); j += 2) v->map.emplace_back(lst[j], lst[j + 1]);
        }
        return v;
    }
    if (name == "torch.Size" || name == "builtins.list" || name == "builtins.tuple") {
        if (!items.empty()) return items[0];
    }
    if (name == "builtins.set" || name == "builtins.frozenset") {
        auto v = std::make_shared<PValue>();
        v->kind = PValue::LIST;
        if (!items.empty()) v->items = items[0]->items;
        return v;
    }
    auto v = std::make_shared<PValue>();
    v->kind = PValue::OBJ;
    v->cls = name;
    v->items = items;
    return v;
}

}  // namespace

P pickle_load(const std::vector<uint8_t>& buf) {
    Pickle p(buf);
    return p.load();
}

// ================================================================ accessors
const P* pdict_get(const P& d, const char* key) {
    if (!d || d->kind != PValue::DICT) return nullptr;
    for (auto& kv : d->map) {
        if (kv.first && kv.first->kind == PValue::STR && kv.first->s == key) return &kv.second;
    }
    return nullptr;
}

P pdict_get2(const P& d, const char* key) {
    const P* p = pdict_get(d, key);
    return p ? *p : P();
}

std::string pstr(const P& v) {
    if (!v) return "";
    if (v->kind == PValue::STR || v->kind == PValue::BYTES) return v->s;
    if (v->kind == PValue::GLOBAL || v->kind == PValue::OBJ) return v->s.empty() ? v->cls : v->s;
    return "";
}

int64_t pint(const P& v, int64_t def) {
    if (!v) return def;
    if (v->kind == PValue::INT) return v->i;
    if (v->kind == PValue::BOOL) return v->b ? 1 : 0;
    if (v->kind == PValue::FLOAT) return (int64_t)v->f;
    if (v->kind == PValue::STR) return atoll(v->s.c_str());
    return def;
}

double pfloat(const P& v, double def) {
    if (!v) return def;
    if (v->kind == PValue::FLOAT) return v->f;
    if (v->kind == PValue::INT) return (double)v->i;
    return def;
}

bool pbool(const P& v, bool def) {
    if (!v) return def;
    if (v->kind == PValue::BOOL) return v->b;
    if (v->kind == PValue::INT) return v->i != 0;
    return def;
}

std::string ptype_name(const P& v) {
    if (!v) return "None";
    switch (v->kind) {
        case PValue::NONE: return "None";
        case PValue::BOOL: return "bool";
        case PValue::INT: return "int";
        case PValue::FLOAT: return "float";
        case PValue::STR: return "str";
        case PValue::BYTES: return "bytes";
        case PValue::TUPLE: return "tuple";
        case PValue::LIST: return "list";
        case PValue::DICT: return "dict";
        case PValue::GLOBAL: return v->s;
        case PValue::OBJ: return v->cls;
        case PValue::STORAGE: return v->s;
        case PValue::TENSOR: return "Tensor";
    }
    return "?";
}

// ================================================================ torch .pt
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
