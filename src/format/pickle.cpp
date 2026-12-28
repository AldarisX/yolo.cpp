// pickle.cpp - tiny pickle VM used by the torch .pt loader.
#include "format/pickle.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <map>

namespace yolo {

static uint32_t rd32(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static uint64_t rd64(const uint8_t* p) { return (uint64_t)rd32(p) | ((uint64_t)rd32(p + 4) << 32); }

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

}  // namespace yolo
