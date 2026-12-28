// ptdump - inspect a torch .pt checkpoint: module tree, attributes, tensors
#include "format/pt.h"
#include "format/pickle.h"
#include "format/zip.h"
#include "core/base.h"

#include <cstdio>
#include <string>
#include <vector>
#include <algorithm>

using namespace yolo;

static std::string short_cls(const std::string& cls) {
    auto pos = cls.rfind('.');
    return pos == std::string::npos ? cls : cls.substr(pos + 1);
}

static std::string shape_of(const P& t) {
    std::string s = "[";
    for (size_t i = 0; i < t->sizes.size(); i++) {
        if (i) s += ",";
        s += std::to_string(t->sizes[i]);
    }
    return s + "]";
}

static std::string small(const P& v) {
    if (!v) return "None";
    switch (v->kind) {
        case PValue::INT: return std::to_string(v->i);
        case PValue::BOOL: return v->b ? "T" : "F";
        case PValue::FLOAT: return strfmt("%g", v->f);
        case PValue::STR: return v->s.size() > 40 ? v->s.substr(0, 40) + ".." : v->s;
        case PValue::NONE: return "None";
        case PValue::TENSOR: return "T" + shape_of(v);
        case PValue::LIST:
        case PValue::TUPLE: {
            std::string s = v->kind == PValue::TUPLE ? "(" : "[";
            for (size_t i = 0; i < v->items.size() && i < 8; i++) {
                if (i) s += ",";
                s += small(v->items[i]);
            }
            if (v->items.size() > 8) s += ",..";
            s += v->kind == PValue::TUPLE ? ")" : "]";
            return s;
        }
        default: return ptype_name(v);
    }
}

static P children_of(const P& o) { return o && o->state ? pdict_get2(o->state, "_modules") : P(); }

static void dump_scalars(const P& o, const char* pad) {
    if (!o->state) return;
    for (auto& a : o->state->map) {
        const std::string& k = a.first->s;
        const P& v = a.second;
        if (k.empty() || k[0] == '_' || k == "training") continue;
        if (!v) continue;
        if (v->kind == PValue::TENSOR || v->kind == PValue::OBJ || v->kind == PValue::DICT) continue;
        if (v->kind == PValue::LIST && !v->items.empty() && v->items[0] && v->items[0]->kind == PValue::OBJ) continue;
        printf("%s%-10s %s\n", pad, k.c_str(), small(v).c_str());
    }
}

static void dump_tensors(const P& o, const char* pad) {
    if (!o->state) return;
    for (const char* sec : {"_parameters", "_buffers"}) {
        P d = pdict_get2(o->state, sec);
        if (!d || d->kind != PValue::DICT) continue;
        for (auto& kv : d->map) {
            const P& t = kv.second;
            if (!t || t->kind != PValue::TENSOR) continue;
            printf("%s%-10s T%-14s %s\n", pad, kv.first->s.c_str(), shape_of(t).c_str(),
                   t->storage ? t->storage->s.c_str() : "");
        }
    }
}

static void dump_module(const P& o, int indent) {
    std::string pad((size_t)indent * 2, ' ');
    printf("%s<%s>\n", pad.c_str(), short_cls(o->cls).c_str());
    dump_scalars(o, (pad + "  ").c_str());
    dump_tensors(o, (pad + "  ").c_str());
    P ch = children_of(o);
    if (ch && ch->kind == PValue::DICT) {
        for (auto& kv : ch->map) {
            const P& c = kv.second;
            if (!c || c->kind != PValue::OBJ) continue;
            printf("%s  .%s ->\n", pad.c_str(), kv.first->s.c_str());
            dump_module(c, indent + 2);
        }
    }
}

static void brief(const P& o, const std::string& path, int depth) {
    std::string attrs;
    if (o->state) {
        for (auto& a : o->state->map) {
            const std::string& k = a.first->s;
            const P& v = a.second;
            if (k.empty() || k[0] == '_' || k == "training" || k == "type" || k == "i" || k == "inplace") continue;
            if (!v) continue;
            if (v->kind == PValue::TENSOR || v->kind == PValue::OBJ || v->kind == PValue::DICT) continue;
            if (v->kind == PValue::LIST && !v->items.empty() && v->items[0] && v->items[0]->kind == PValue::OBJ) continue;
            attrs += " " + k + "=" + small(v);
        }
    }
    printf("%s%s%s\n", std::string((size_t)depth * 2, ' ').c_str(), path.c_str(), attrs.c_str());
    P ch = children_of(o);
    if (ch && ch->kind == PValue::DICT)
        for (auto& kv : ch->map) {
            const P& c = kv.second;
            if (c && c->kind == PValue::OBJ) brief(c, "." + kv.first->s, depth + 1);
        }
}
static void dump_seq(const P& seq) {
    P ch = children_of(seq);
    if (!ch || ch->kind != PValue::DICT) { printf("no children\n"); return; }
    for (auto& kv : ch->map) {
        const P& v = kv.second;
        if (!v || v->kind != PValue::OBJ) continue;
        printf("\n===== [%s] %s\n", kv.first->s.c_str(), short_cls(v->cls).c_str());
        dump_module(v, 1);
    }
}

int main(int argc, char** argv) {
    if (argc < 2) {
        printf("usage: ptdump <model.pt>\n");
        return 1;
    }
    try {
        PtFile pt;
        pt.load(argv[1]);
        const P& m = pt.model_obj();
        printf("== model: %s   storages: %zu\n", m->cls.c_str(), pt.storages().size());
        if (m->state) {
            for (auto& kv : m->state->map) {
                const std::string& k = kv.first->s;
                const P& v = kv.second;
                if (k == "names") {
                    std::string s;
                    int n = 0;
                    for (auto& d : v->map) {
                        if (n++ >= 6) { s += ",..."; break; }
                        s += " " + strfmt("%lld", (long long)pint(d.first)) + ":" + pstr(d.second);
                    }
                    printf("== names (%zu)%s\n", v->map.size(), s.c_str());
                } else if (k == "nc" || k == "stride" || k == "save" || k == "yaml_file") {
                    printf("== %s = %s\n", k.c_str(), small(v).c_str());
                }
            }
        }
        P seq = pdict_get2(children_of(m), "model");
        if (!seq) { printf("no Sequential 'model'\n"); return 1; }
        if (getenv("BRIEF")) { P ch = children_of(seq); if (ch) for (auto& kv : ch->map) { const P& v = kv.second; if (v && v->kind == PValue::OBJ) { printf("[%s] ", kv.first->s.c_str()); brief(v, short_cls(v->cls).c_str(), 0); } } } else dump_seq(seq);
        printf("\nOK\n");
    } catch (const std::exception& e) {
        printf("ERROR: %s\n", e.what());
        return 1;
    }
    return 0;
}
