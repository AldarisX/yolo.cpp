// build_model.cpp - turn a torch .pt module tree into the IR + weights
#include "graph.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>

namespace yolo {

static std::string short_name(const std::string& cls) {
    auto p = cls.rfind('.');
    return p == std::string::npos ? cls : cls.substr(p + 1);
}

static P child(const P& o, const char* name) {
    if (!o || !o->state) return P();
    P mods = pdict_get2(o->state, "_modules");
    P v = pdict_get2(mods, name);
    return (v && v->kind == PValue::OBJ) ? v : P();
}

static P children_dict(const P& o) {
    if (!o || !o->state) return P();
    return pdict_get2(o->state, "_modules");
}

static P param(const P& o, const char* name) {
    if (!o || !o->state) return P();
    P p = pdict_get2(o->state, "_parameters");
    if (P v = pdict_get2(p, name)) return v->kind == PValue::TENSOR ? v : P();
    P b = pdict_get2(o->state, "_buffers");
    if (P v = pdict_get2(b, name)) return v->kind == PValue::TENSOR ? v : P();
    return P();
}

static int64_t iattr(const P& o, const char* name, int64_t def) {
    if (!o || !o->state) return def;
    P v = pdict_get2(o->state, name);
    return pint(v, def);
}

static double dattr(const P& o, const char* name, double def) {
    if (!o || !o->state) return def;
    P v = pdict_get2(o->state, name);
    return pfloat(v, def);
}

static std::string sattr(const P& o, const char* name, const char* def = "") {
    if (!o || !o->state) return def;
    P v = pdict_get2(o->state, name);
    return v ? pstr(v) : def;
}

// pair attribute such as kernel_size=(3,3)
static void pair_attr(const P& o, const char* name, int* a, int* b, int def) {
    *a = *b = def;
    if (!o || !o->state) return;
    P v = pdict_get2(o->state, name);
    if (!v) return;
    if (v->kind == PValue::TUPLE || v->kind == PValue::LIST) {
        if (v->items.size() >= 1) *a = (int)pint(v->items[0], def);
        if (v->items.size() >= 2) *b = (int)pint(v->items[1], def);
        else *b = *a;
    } else {
        *a = *b = (int)pint(v, def);
    }
}

static int new_tensor(Model& m, TensorDesc d, TensorKind kind, std::vector<float>&& data = {}) {
    int id = m.g.add_tensor(d);
    Tensor t;
    t.desc = d;
    t.kind = kind;
    t.host = std::move(data);
    m.tensors.push_back(std::move(t));
    return id;
}

static Node& push_node(Model& m, Op op, std::vector<int> in, std::vector<TensorDesc> outs) {
    Node nd;
    nd.op = op;
    nd.in = std::move(in);
    for (auto& d : outs) {
        Node tmp;
        (void)tmp;
        int id = new_tensor(m, d, TensorKind::Activation);
        nd.out.push_back(id);
    }
    m.g.nodes.push_back(std::move(nd));
    return m.g.nodes.back();
}

static TensorDesc conv_out_desc(const TensorDesc& in, const ConvAttrs& a) {
    TensorDesc d;
    d.n = in.n;
    d.c = 0;  // set by caller
    d.h = (in.h + 2 * a.ph - a.dh * (a.kh - 1) - 1) / a.sh + 1;
    d.w = (in.w + 2 * a.pw - a.dw * (a.kw - 1) - 1) / a.sw + 1;
    return d;
}

static std::string small_val(const P& v) {
    if (!v) return "None";
    switch (v->kind) {
        case PValue::INT: return std::to_string(v->i);
        case PValue::BOOL: return v->b ? "True" : "False";
        case PValue::FLOAT: return strfmt("%g", v->f);
        case PValue::STR: return v->s;
        case PValue::TENSOR: return "Tensor";
        case PValue::NONE: return "None";
        case PValue::OBJ: return "obj:" + v->cls;
        case PValue::LIST:
        case PValue::TUPLE: {
            std::string s = "[";
            for (auto& x : v->items) s += small_val(x) + ",";
            return s + "]";
        }
        default: return "?";
    }
}

struct Builder {
    Model& m;
    const PtFile& pt;
    std::vector<int> layer_out;
    int imgsz = 640;

    Builder(Model& mm, const PtFile& p) : m(mm), pt(p) {}

    // ---- low level emitters
    int emit_conv_raw(const P& conv2d, const P& bn, int x, bool with_act, const std::string& tag) {
        const int ic = (int)iattr(conv2d, "in_channels", 0);
        const int oc = (int)iattr(conv2d, "out_channels", 0);
        ConvAttrs a;
        pair_attr(conv2d, "kernel_size", &a.kh, &a.kw, 1);
        pair_attr(conv2d, "stride", &a.sh, &a.sw, 1);
        pair_attr(conv2d, "padding", &a.ph, &a.pw, 0);
        pair_attr(conv2d, "dilation", &a.dh, &a.dw, 1);
        a.groups = (int)iattr(conv2d, "groups", 1);
        a.bias = true;

        P wv = param(conv2d, "weight");
        if (!wv) fail(tag + ": conv has no weight");
        std::vector<float> w = pt.tensor_f32(wv);
        const int icg = ic / a.groups;
        const int64_t ksize = (int64_t)icg * a.kh * a.kw;
        if ((int64_t)w.size() != (int64_t)oc * ksize)
            fail(strfmt("%s: weight size %zu != %d*%d (groups=%d)", tag.c_str(), w.size(), oc, (int)ksize, a.groups));

        std::vector<float> b((size_t)oc, 0.f);
        if (P bv = param(conv2d, "bias")) {
            std::vector<float> tmp = pt.tensor_f32(bv);
            for (int o = 0; o < oc && o < (int)tmp.size(); o++) b[(size_t)o] = tmp[(size_t)o];
        }

        if (bn) {
            const double eps = dattr(bn, "eps", 1e-5);
            auto g = pt.tensor_f32(param(bn, "weight"));
            auto beta = pt.tensor_f32(param(bn, "bias"));
            auto mean = pt.tensor_f32(param(bn, "running_mean"));
            auto var = pt.tensor_f32(param(bn, "running_var"));
            if ((int)g.size() != oc) fail(tag + ": bn size mismatch");
            for (int o = 0; o < oc; o++) {
                const float s = g[(size_t)o] / std::sqrt(var[(size_t)o] + (float)eps);
                for (int64_t k = 0; k < ksize; k++) w[(size_t)o * ksize + k] *= s;
                b[(size_t)o] = beta[(size_t)o] + (b[(size_t)o] - mean[(size_t)o]) * s;
            }
        }

        TensorDesc wd;
        wd.n = 1;
        wd.c = oc;
        wd.h = icg;
        wd.w = (int)(a.kh * a.kw);
        int wid = new_tensor(m, wd, TensorKind::Weight, std::move(w));
        TensorDesc bd;
        bd.n = 1;
        bd.c = oc;
        bd.h = 1;
        bd.w = 1;
        int bid = new_tensor(m, bd, TensorKind::Bias, std::move(b));

        const TensorDesc in = m.D(x);
        TensorDesc od = conv_out_desc(in, a);
        od.c = oc;
        a.act = with_act ? 1 : 0;  // SiLU is fused into the conv epilogue (no separate node)
        Node& nd = push_node(m, Op::Conv, {x, wid, bid}, {od});
        nd.conv = a;
        nd.name = tag;
        return nd.out[0];
    }

    // ultralytics Conv module: conv + bn + act
    int emit_conv_module(const P& conv, int x, const std::string& tag) {
        P c2d = child(conv, "conv");
        P bn = child(conv, "bn");
        P act = child(conv, "act");
        if (!c2d) fail(tag + ": no .conv child");
        // ultralytics Conv(act=False) stores nn.Identity, which must not emit a SiLU
        bool act_on = false;
        if (act) {
            const std::string cn = short_name(act->cls);
            if (cn == "SiLU" || cn == "Silu") act_on = true;
            else if (cn != "Identity") fail(tag + ": unsupported activation " + cn);
        }
        return emit_conv_raw(c2d, bn, x, act_on, tag);
    }

    int emit_sequential(const P& seq, int x, const std::string& tag) {
        P ch = children_dict(seq);
        if (!ch || ch->kind != PValue::DICT) fail(tag + ": Sequential without children");
        int cur = x;
        for (auto& kv : ch->map) {
            if (!kv.second || kv.second->kind != PValue::OBJ) continue;
            cur = emit(kv.second, {cur}, tag + "." + kv.first->s);
        }
        return cur;
    }

    int emit_silu(int x, const std::string& tag) {
        Node& nd = push_node(m, Op::Silu, {x}, {m.D(x)});
        nd.name = tag;
        return nd.out[0];
    }

    int emit_add(int a, int b, const std::string& tag) {
        TensorDesc d = m.D(a);
        if (d.c != m.D(b).c || d.h != m.D(b).h || d.w != m.D(b).w)
            fail(strfmt("%s: add shape mismatch %s + %s", tag.c_str(), d.str().c_str(), m.D(b).str().c_str()));
        Node& nd = push_node(m, Op::Add, {a, b}, {d});
        nd.name = tag;
        return nd.out[0];
    }

    int emit_concat(const std::vector<int>& ins, int axis, const std::string& tag) {
        TensorDesc d = m.D(ins[0]);
        int c = 0;
        for (int t : ins) {
            const TensorDesc& s = m.D(t);
            if (axis != 1) fail(tag + ": only channel concat supported");
            if (s.n != d.n || s.h != d.h || s.w != d.w)
                fail(strfmt("%s: concat spatial mismatch %s vs %s", tag.c_str(), d.str().c_str(), s.str().c_str()));
            c += s.c;
        }
        d.c = c;
        Node& nd = push_node(m, Op::Concat, ins, {d});
        nd.axis = axis;
        nd.name = tag;
        return nd.out[0];
    }

    std::vector<int> emit_split(int x, int axis, const std::vector<int>& sizes, const std::string& tag) {
        const TensorDesc d = m.D(x);
        int dims[4] = {d.n, d.c, d.h, d.w};
        int total = 0;
        for (int s : sizes) total += s;
        if (axis < 0 || axis > 3) fail(tag + ": bad split axis");
        if (total != dims[axis])
            fail(strfmt("%s: split %d != %d (axis %d)", tag.c_str(), total, dims[axis], axis));
        std::vector<TensorDesc> outs;
        for (int s : sizes) {
            int cd[4] = {dims[0], dims[1], dims[2], dims[3]};
            cd[axis] = s;
            outs.push_back(TensorDesc{cd[0], cd[1], cd[2], cd[3]});
        }
        Node& nd = push_node(m, Op::Split, {x}, outs);
        nd.axis = axis;
        nd.sizes = sizes;
        nd.name = tag;
        return nd.out;
    }

    int emit_upsample(int x, int scale, const std::string& tag) {
        TensorDesc d = m.D(x);
        d.h *= scale;
        d.w *= scale;
        Node& nd = push_node(m, Op::Upsample, {x}, {d});
        nd.scale = (float)scale;
        nd.name = tag;
        return nd.out[0];
    }

    int emit_maxpool(int x, int k, int s, int p, const std::string& tag) {
        TensorDesc d = m.D(x);
        d.h = (d.h + 2 * p - k) / s + 1;
        d.w = (d.w + 2 * p - k) / s + 1;
        Node& nd = push_node(m, Op::MaxPool, {x}, {d});
        nd.k = k;
        nd.s = s;
        nd.p = p;
        nd.name = tag;
        return nd.out[0];
    }

    int emit_reshape(int x, const std::vector<int>& dims, const std::string& tag) {
        const TensorDesc d = m.D(x);
        int64_t total = (int64_t)dims[0] * dims[1] * dims[2] * dims[3];
        if (total != d.elems())
            fail(strfmt("%s: reshape %s -> [%d,%d,%d,%d] element mismatch", tag.c_str(), d.str().c_str(), dims[0],
                        dims[1], dims[2], dims[3]));
        TensorDesc o{dims[0], dims[1], dims[2], dims[3]};
        Node& nd = push_node(m, Op::Reshape, {x}, {o});
        nd.sizes = dims;
        nd.name = tag;
        return nd.out[0];
    }

    int emit_transpose(int x, const std::vector<int>& perm, const std::string& tag) {
        const TensorDesc d = m.D(x);
        int dims[4] = {d.n, d.c, d.h, d.w};
        TensorDesc o{dims[perm[0]], dims[perm[1]], dims[perm[2]], dims[perm[3]]};
        Node& nd = push_node(m, Op::Transpose, {x}, {o});
        nd.sizes = perm;
        nd.name = tag;
        return nd.out[0];
    }

    int emit_matmul(int a, int b, const std::string& tag) {
        const TensorDesc& da = m.D(a);
        const TensorDesc& db = m.D(b);
        if (da.n != db.n || da.c != db.c) fail(tag + ": batched matmul batch mismatch");
        if (da.w != db.h) fail(strfmt("%s: matmul %s @ %s", tag.c_str(), da.str().c_str(), db.str().c_str()));
        TensorDesc o{da.n, da.c, da.h, db.w};
        Node& nd = push_node(m, Op::MatMul, {a, b}, {o});
        nd.name = tag;
        return nd.out[0];
    }

    int emit_softmax(int x, int axis, const std::string& tag) {
        Node& nd = push_node(m, Op::Softmax, {x}, {m.D(x)});
        nd.axis = axis;
        nd.name = tag;
        return nd.out[0];
    }

    int emit_scale(int x, float s, const std::string& tag) {
        Node& nd = push_node(m, Op::Mul, {x}, {m.D(x)});
        nd.scale = s;
        nd.name = tag;
        return nd.out[0];
    }

    // ---- blocks
    int emit_bottleneck(const P& mod, int x, const std::string& tag) {
        int y = emit_conv_module(child(mod, "cv1"), x, tag + ".cv1");
        y = emit_conv_module(child(mod, "cv2"), y, tag + ".cv2");
        const bool add = iattr(mod, "add", 1) != 0;
        if (add) y = emit_add(x, y, tag + ".add");
        return y;
    }

    int emit_c2f(const P& mod, int x, const std::string& tag) {
        int y = emit_conv_module(child(mod, "cv1"), x, tag + ".cv1");
        const int c = m.D(y).c;
        auto halves = emit_split(y, 1, {c / 2, c - c / 2}, tag + ".chunk");
        std::vector<int> ys = halves;
        P ml = child(mod, "m");
        P ch = children_dict(ml);
        if (ch && ch->kind == PValue::DICT) {
            for (auto& kv : ch->map) {
                if (!kv.second || kv.second->kind != PValue::OBJ) continue;
                ys.push_back(emit(kv.second, {ys.back()}, tag + ".m" + kv.first->s));
            }
        }
        int cat = emit_concat(ys, 1, tag + ".cat");
        return emit_conv_module(child(mod, "cv2"), cat, tag + ".cv2");
    }

    // C3k: cv3(cat((m(cv1(x)), cv2(x))))  -- the bottleneck chain applies to cv1's output
    int emit_c3k(const P& mod, int x, const std::string& tag) {
        int a = emit_conv_module(child(mod, "cv1"), x, tag + ".cv1");
        int b = emit_conv_module(child(mod, "cv2"), x, tag + ".cv2");
        P ml = child(mod, "m");
        P ch = children_dict(ml);
        if (ch && ch->kind == PValue::DICT) {
            for (auto& kv : ch->map) {
                if (!kv.second || kv.second->kind != PValue::OBJ) continue;
                a = emit(kv.second, {a}, tag + ".m" + kv.first->s);
            }
        }
        int cat = emit_concat({a, b}, 1, tag + ".cat");
        return emit_conv_module(child(child(mod, "cv3") ? mod : mod, "cv3"), cat, tag + ".cv3");
    }

    int emit_sppf(const P& mod, int x, const std::string& tag) {
        int y = emit_conv_module(child(mod, "cv1"), x, tag + ".cv1");
        P mp = child(mod, "m");
        int k = (int)iattr(mp, "kernel_size", 5);
        int s = (int)iattr(mp, "stride", 1);
        int p = (int)iattr(mp, "padding", k / 2);
        std::vector<int> ys{y};
        for (int i = 0; i < 3; i++) ys.push_back(emit_maxpool(ys.back(), k, s, p, tag + ".mp" + std::to_string(i)));
        int cat = emit_concat(ys, 1, tag + ".cat");
        int out = emit_conv_module(child(mod, "cv2"), cat, tag + ".cv2");
        if (iattr(mod, "add", 0) != 0) out = emit_add(x, out, tag + ".add");  // SPPF(shortcut=True)
        return out;
    }

    int emit_attention(const P& mod, int x, const std::string& tag) {
        const int nh = (int)iattr(mod, "num_heads", 8);
        const int kd = (int)iattr(mod, "key_dim", 0);
        const int hd = (int)iattr(mod, "head_dim", 0);
        const float scale = (float)dattr(mod, "scale", 1.0 / std::sqrt((double)kd));
        const TensorDesc xd = m.D(x);
        const int N = xd.h * xd.w;
        const int C = xd.c;
        if (kd <= 0 || hd <= 0 || nh * hd != C) fail(tag + ": bad attention config");

        int qkv = emit_conv_module(child(mod, "qkv"), x, tag + ".qkv");  // C + 2*nh*kd
        if (m.D(qkv).c != C + 2 * nh * kd) fail(tag + ": qkv channel mismatch");
        int qkv3 = emit_reshape(qkv, {xd.n, nh, 2 * kd + hd, N}, tag + ".view");
        auto parts = emit_split(qkv3, 2, {kd, kd, hd}, tag + ".split");
        int q = parts[0], k = parts[1], v = parts[2];

        int qt = emit_transpose(q, {0, 1, 3, 2}, tag + ".qT");  // [B,nh,N,kd]
        int attn = emit_matmul(qt, k, tag + ".qk");              // [B,nh,N,N]
        attn = emit_scale(attn, scale, tag + ".scale");
        attn = emit_softmax(attn, 3, tag + ".softmax");
        int attnT = emit_transpose(attn, {0, 1, 3, 2}, tag + ".attnT");  // [B,nh,N,N]
        int vattn = emit_matmul(v, attnT, tag + ".vattn");               // [B,nh,hd,N]
        int flat = emit_reshape(vattn, {xd.n, C, xd.h, xd.w}, tag + ".flat");
        // position encoding is applied to v (not to the attention output):
        //   x = (v @ attn^T).view(B,C,H,W) + pe(v.reshape(B,C,H,W))
        int vflat = emit_reshape(v, {xd.n, C, xd.h, xd.w}, tag + ".vflat");
        int pe = emit_conv_module(child(mod, "pe"), vflat, tag + ".pe");
        int sum = emit_add(flat, pe, tag + ".add");
        return emit_conv_module(child(mod, "proj"), sum, tag + ".proj");
    }

    int emit_psablock(const P& mod, int x, const std::string& tag) {
        int a = emit(mod_attn(mod), {x}, tag + ".attn");
        int y = emit_add(x, a, tag + ".add1");
        int f = emit_sequential(child(mod, "ffn"), y, tag + ".ffn");
        return emit_add(y, f, tag + ".add2");
    }

    static P mod_attn(const P& mod) { return child(mod, "attn"); }

    int emit_c2psa(const P& mod, int x, const std::string& tag) {
        int y = emit_conv_module(child(mod, "cv1"), x, tag + ".cv1");
        const int c = m.D(y).c;
        auto halves = emit_split(y, 1, {c / 2, c - c / 2}, tag + ".chunk");
        int b = halves[1];
        P ml = child(mod, "m");
        P ch = children_dict(ml);
        if (ch && ch->kind == PValue::DICT)
            for (auto& kv : ch->map) {
                if (!kv.second || kv.second->kind != PValue::OBJ) continue;
                b = emit(kv.second, {b}, tag + ".m" + kv.first->s);
            }
        int cat = emit_concat({halves[0], b}, 1, tag + ".cat");
        return emit_conv_module(child(mod, "cv2"), cat, tag + ".cv2");
    }

    int emit_detect(const P& mod, const std::vector<int>& ins, const std::string& tag) {
        if (getenv("YOLO_DETECT")) {
            fprintf(stderr, "Detect state keys:");
            for (auto& kv : mod->state->map) fprintf(stderr, " %s=%s", kv.first->s.c_str(), small_val(kv.second).c_str());
            fprintf(stderr, "\n");
        }
        const int nc = (int)iattr(mod, "nc", 80);
        const int reg_max = (int)iattr(mod, "reg_max", 16);
        const int nl = (int)iattr(mod, "nl", 3);
        m.meta.nc = nc;
        m.meta.reg_max = reg_max;
        m.meta.nl = nl;
        P cv2 = child(mod, "cv2"), cv3 = child(mod, "cv3");
        m.meta.end2end = false;
        // ultralytics only uses the one-to-one head when Detect._end2end is set (or the one-to-many head is fused away)
        bool want_e2e = false;
        if (P e2e = pdict_get2(mod->state, "_end2end")) want_e2e = pbool(e2e, false);
        if (const char* h = getenv("YOLO_HEAD")) {
            if (std::string(h) == "one2one") want_e2e = true;
            else if (std::string(h) == "one2many") want_e2e = false;
        }
        if (P o2 = child(mod, "one2one_cv2"); o2 && want_e2e) {
            cv2 = o2;
            cv3 = child(mod, "one2one_cv3");
            m.meta.end2end = true;
            m.meta.max_det = (int)iattr(mod, "max_det", 300);
        }
        P c2 = children_dict(cv2), c3 = children_dict(cv3);
        if (!c2 || !c3) fail(tag + ": Detect head has no cv2/cv3");
        int last = -1;
        for (int i = 0; i < nl && i < (int)ins.size(); i++) {
            P b2 = pdict_get2(c2, std::to_string(i).c_str());
            P b3 = pdict_get2(c3, std::to_string(i).c_str());
            if (!b2 || !b3) fail(tag + ": missing head branch " + std::to_string(i));
            int y2 = emit(b2, {ins[(size_t)i]}, strfmt("%s.cv2.%d", tag.c_str(), i));
            int y3 = emit(b3, {ins[(size_t)i]}, strfmt("%s.cv3.%d", tag.c_str(), i));
            int cat = emit_concat({y2, y3}, 1, strfmt("%s.cat.%d", tag.c_str(), i));
            m.g.outputs.push_back(cat);
            last = cat;
        }
        return last;
    }

    // ---- dispatch
    int emit(const P& mod, const std::vector<int>& ins, const std::string& tag) {
        if (!mod) fail(tag + ": null module");
        const std::string cls = short_name(mod->cls);
        if (ins.empty()) fail(tag + ": no input");

        if (cls == "Conv2d") return emit_conv_raw(mod, P(), ins[0], false, tag);
        if (cls == "Conv" || cls == "DWConv" || cls == "Focus") return emit_conv_module(mod, ins[0], tag);
        if (cls == "Bottleneck") return emit_bottleneck(mod, ins[0], tag);
        if (cls == "C2f" || cls == "C3k2" || cls == "C2" ) return emit_c2f(mod, ins[0], tag);
        if (cls == "C3k" || cls == "C3") return emit_c3k(mod, ins[0], tag);
        if (cls == "SPPF" || cls == "SPP") return emit_sppf(mod, ins[0], tag);
        if (cls == "C2PSA") return emit_c2psa(mod, ins[0], tag);
        if (cls == "PSABlock") return emit_psablock(mod, ins[0], tag);
        if (cls == "Attention") return emit_attention(mod, ins[0], tag);
        if (cls == "Sequential") return emit_sequential(mod, ins[0], tag);
        if (cls == "Upsample") {
            int sc = (int)iattr(mod, "scale_factor", 2);
            return emit_upsample(ins[0], sc, tag);
        }
        if (cls == "Concat") return emit_concat(ins, (int)iattr(mod, "d", 1), tag);
        if (cls == "MaxPool2d") {
            int k = 0, s = 1, p = 0;
            pair_attr(mod, "kernel_size", &k, &s, 1);
            pair_attr(mod, "stride", &s, &p, 1);
            pair_attr(mod, "padding", &p, &p, 0);
            return emit_maxpool(ins[0], k, s >= 1 ? s : 1, p, tag);
        }
        if (cls == "Identity") return ins[0];
        if (cls == "Detect") return emit_detect(mod, ins, tag);
        fail(tag + ": unsupported module class " + mod->cls);
        return -1;
    }
};

static int resolve_from(const P& f, int layer) {
    int v = (int)pint(f, -1);
    return v < 0 ? layer + v : v;
}

void build_model_from_pt(const PtFile& pt, Model& m, int imgsz, bool dump_graph) {
    const P& root = pt.model_obj();
    m.meta.imgsz = imgsz;
    // class names
    if (P names = pdict_get2(root->state, "names")) {
        if (names->kind == PValue::DICT)
            for (auto& kv : names->map) m.meta.names.push_back(pstr(kv.second));
    }
    if (P nc = pdict_get2(root->state, "nc")) m.meta.nc = (int)pint(nc, 80);

    P seq = pdict_get2(children_dict(root), "model");
    if (!seq) fail("model has no 'model' Sequential");
    P layers = children_dict(seq);
    if (!layers) fail("no layers");

    // graph input
    TensorDesc in_desc{1, 3, imgsz, imgsz};
    m.input_tid = new_tensor(m, in_desc, TensorKind::Input);
    m.g.inputs.push_back(m.input_tid);

    Builder b(m, pt);
    b.imgsz = imgsz;

    // collect (index, module) in order
    std::vector<std::pair<int, P>> mods;
    for (auto& kv : layers->map) {
        if (!kv.second || kv.second->kind != PValue::OBJ) continue;
        mods.emplace_back(atoi(kv.first->s.c_str()), kv.second);
    }
    std::sort(mods.begin(), mods.end(), [](auto& a, auto& c) { return a.first < c.first; });

    std::vector<int> outs((size_t)mods.size() + 1, -1);
    outs[0] = m.input_tid;

    for (auto& im : mods) {
        const int idx = im.first;
        const P& mod = im.second;
        const std::string cls = short_name(mod->cls);
        // resolve inputs from f
        std::vector<int> ins;
        P f = pdict_get2(mod->state, "f");
        if (f && (f->kind == PValue::LIST || f->kind == PValue::TUPLE) && !f->items.empty()) {
            for (auto& x : f->items) {
                int src = (int)pint(x, -1);
                int li = src < 0 ? idx + src + 1 : src + 1;
                if (li < 0 || li >= (int)outs.size() || outs[(size_t)li] < 0)
                    fail(strfmt("layer %d (%s): bad 'from' index %d", idx, cls.c_str(), src));
                ins.push_back(outs[(size_t)li]);
            }
        } else {
            int src = f ? (int)pint(f, -1) : -1;
            int li = src < 0 ? idx + src + 1 : src + 1;
            if (li >= 0 && li < (int)outs.size() && outs[(size_t)li] >= 0) ins.push_back(outs[(size_t)li]);
            else if (outs[(size_t)idx] >= 0) ins.push_back(outs[(size_t)idx]);
            else fail(strfmt("layer %d (%s): cannot resolve input", idx, cls.c_str()));
        }
        const std::string tag = strfmt("%d.%s", idx, cls.c_str());
        outs[(size_t)idx + 1] = b.emit(mod, ins, tag);
        if ((int)m.layer_out.size() <= idx) m.layer_out.resize((size_t)idx + 1, -1);
        m.layer_out[(size_t)idx] = outs[(size_t)idx + 1];
        if (dump_graph) {
            printf("layer %2d %-10s in=", idx, cls.c_str());
            for (size_t q = 0; q < ins.size(); q++) printf("%s%d%s", q ? "," : "", ins[q], "");
            printf(" -> %d %s\n", outs[(size_t)idx + 1], m.D(outs[(size_t)idx + 1]).str().c_str());
        }
    }

    // family + strides
    bool has_c3k2 = false, has_psa = false;
    for (auto& im : mods) {
        std::string c = short_name(im.second->cls);
        if (c == "C3k2" || c == "C3k") has_c3k2 = true;
        if (c == "C2PSA") has_psa = true;
    }
    if (m.meta.reg_max <= 1) m.meta.family = "yolo26";
    else if (has_c3k2 || has_psa) m.meta.family = "yolo11";
    else m.meta.family = "yolov8";

    if (P st = param(root, "stride")) {
        auto v = pt.tensor_f32(st);
        m.meta.strides.clear();
        for (float f : v) m.meta.strides.push_back((int)std::lround(f));
    }
    if ((int)m.meta.strides.size() != m.meta.nl || m.meta.strides.empty()) {
        m.meta.strides.clear();
        for (int i = 0; i < m.meta.nl; i++) m.meta.strides.push_back(8 << i);
    }
    if (m.g.outputs.empty()) fail("model produced no outputs");
    // Concat sink: when a channel-wise Concat's input comes from a Conv that has no other
    // consumer and the same spatial shape, let that Conv write directly into the Concat
    // buffer at its channel offset. C2f/C3k2/SPPF chains have 1-2 such inputs each, so this
    // removes a good part of the concat copies without changing any numerics.
    if (!(getenv("YOLO_SINK") && *getenv("YOLO_SINK") == '0')) {
        std::vector<int> uses(m.g.descs.size(), 0), producer(m.g.descs.size(), -1);
        for (size_t i = 0; i < m.g.nodes.size(); i++) {
            for (int t : m.g.nodes[i].in) uses[(size_t)t]++;
            for (int t : m.g.nodes[i].out) producer[(size_t)t] = (int)i;
        }
        for (int o : m.g.outputs) uses[(size_t)o]++;  // graph outputs are consumers too
        // `--dump-layers` / the regression harness read these per-layer tensors, so they must
        // stay materialised: sinking them would leave the tensor at zero and silently blind
        // the layer-wise check (this is exactly how two layers first showed cos == 0).
        std::vector<char> keep(m.g.descs.size(), 0);
        for (int t : m.layer_out) keep[(size_t)t] = 1;
        int sunk = 0;
        for (auto& nd : m.g.nodes) {
            if (nd.op != Op::Concat || nd.axis != 1) continue;
            const TensorDesc& od = m.D(nd.out[0]);
            int c_off = 0;
            for (int k = 0; k < (int)nd.in.size(); k++) {
                const int tid = nd.in[(size_t)k];
                const TensorDesc& s = m.D(tid);
                const int pn = producer[(size_t)tid];
                if (pn >= 0 && uses[(size_t)tid] == 1 && !keep[(size_t)tid] &&
                    m.g.nodes[(size_t)pn].op == Op::Conv && m.g.nodes[(size_t)pn].out.size() == 1 && s.n == od.n &&
                    s.h == od.h && s.w == od.w) {
                    m.g.nodes[(size_t)pn].sink_tid = nd.out[0];
                    m.g.nodes[(size_t)pn].sink_off = c_off;
                    nd.skip_in.push_back(k);
                    sunk++;
                }
                c_off += s.c;
            }
        }
        if (getenv("YOLO_INFO")) fprintf(stderr, "concat sink: %d conv inputs written in place\n", sunk);
    }
    if (getenv("YOLO_NODES")) {
        int cnt[16] = {0};
        for (auto& nd : m.g.nodes)
            if (nd.op == Op::MatMul || nd.op == Op::Softmax || nd.op == Op::Transpose ||
                nd.op == Op::Reshape || nd.op == Op::Split)
                printf("  %-9s %-34s in=%s out=%s axis=%d\n", op_name(nd.op), nd.name.c_str(),
                       m.D(nd.in[0]).str().c_str(), m.D(nd.out[0]).str().c_str(), nd.axis);        // conv inventory with shapes + FLOPs, for "where does the time actually go" analysis
        for (auto& nd : m.g.nodes) {
            if (nd.op != Op::Conv) continue;
            const TensorDesc& ci = m.D(nd.in[0]);
            const TensorDesc& co = m.D(nd.out[0]);
            const double macs = (double)(co.c / nd.conv.groups) * co.h * co.w *
                                (double)(ci.c / nd.conv.groups) * nd.conv.kh * nd.conv.kw;
            printf("  conv %-26s k%dx%d s%d g%-4d %s -> %s  K=%-5d %.2f MFLOP\n", nd.name.c_str(), nd.conv.kh,
                   nd.conv.kw, nd.conv.sh, nd.conv.groups, ci.str().c_str(), co.str().c_str(),
                   (ci.c / nd.conv.groups) * nd.conv.kh * nd.conv.kw, 2.0 * macs / 1e6);
        }
    }
    if (dump_graph) {
        printf("family=%s nc=%d reg_max=%d end2end=%d strides=", m.meta.family.c_str(), m.meta.nc, m.meta.reg_max, (int)m.meta.end2end);
        for (int s : m.meta.strides) printf("%d ", s);
        printf("\noutputs:");
        for (int o : m.g.outputs) printf(" %d%s", o, m.D(o).str().c_str());
        printf("\nnodes=%zu tensors=%zu\n", m.g.nodes.size(), m.tensors.size());
    }
}

}  // namespace yolo
