"""GPU backend: Direct3D 11 compute, through ctypes (part of Windows: nothing to install).

Same work as the CPU backend: scaling, which cells changed, glyph and colors. Only the frame goes up and
8 bytes per cell come back; the previous frame and the cells stay on the card. No swap chain, no window.

With several cards: for shapes out of blocks the one with least memory of its own (integrated: as fast, less power and
less copying); for ascii the one with most, unless on battery.
TERMRENDER_GPU chooses another: its number in adapters() or part of its name.
"""
import ctypes as C
import os
import time
import uuid

import numpy as np

from .config import LIGHT_THREADS
from .converter import MODE_MONO, XTERM_LUT, make_lut
from .cpu import RING, use_threads
from .glyphs import build_atlas, find_font
from .kernels import unpack
from .shared import IID_DEVICE1, IID_TEX2D, TEX2D_DESC, SharedTexture

HLSL = r"""
cbuffer Params : register(b0)
{
    uint rows, cols, sw, sh;
    uint srcW, srcH, channels, swapRB;
    uint tw, th, full, thr;
    uint mode, dual, dither, bits;
    uint glyphs, wantHist, area, blockCols;
    float boost, sx, sy, pad1;
    uint ovX, ovY, ovW, ovH;  // the overlay's box in the scaled picture (ovW = 0: none)
};
struct Glyph { float m2half, inv1, inv0, cov; uint on; };

#ifdef SCALE
RWStructuredBuffer<uint> img : register(u0);
RWStructuredBuffer<uint> counters : register(u1);
// an interface laid over the picture (termrender.ui): premultiplied RGB + inverse alpha, one uint per pixel of its box
StructuredBuffer<uint> ov : register(t1);

#ifdef TEXSRC
// a frame that already is a texture on this card (SharedTexture): the view gives it as RGB whatever the order
Texture2D<float4> srcTex : register(t0);

float3 Texel(uint x, uint y) { return srcTex.Load(int3(x, y, 0)).rgb * 255.0; }
#else
StructuredBuffer<uint> src : register(t0);

uint Byte(uint o) { return (src[o >> 2] >> ((o & 3) * 8)) & 255; }

float3 Texel(uint x, uint y)
{
    const uint o = (y * srcW + x) * channels;
    if (channels == 1)
    {
        const float v = Byte(o);
        return float3(v, v, v);
    }
    const float3 c = float3(Byte(o), Byte(o + 1), Byte(o + 2));
    return swapRB ? c.zyx : c;
}
#endif

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= tw || id.y >= th)
        return;
    float3 c = 0;
    if (area)
    {
        // average of the piece of the source under this pixel
        const float2 a = float2(id.xy) * float2(sx, sy);
        const float2 b = min(a + float2(sx, sy), float2(srcW, srcH));
        const uint2 p0 = min(uint2(a + 1e-3), uint2(srcW, srcH) - 1);
        const uint2 p1 = clamp(uint2(ceil(b - 1e-3)), p0 + 1, uint2(srcW, srcH));
        float sum = 0;
        [loop] for (uint y = p0.y; y < p1.y; ++y)
        {
            const float wy = max(min(y + 1.0, b.y) - max(float(y), a.y), 1e-6);
            [loop] for (uint x = p0.x; x < p1.x; ++x)
            {
                const float w = wy * max(min(x + 1.0, b.x) - max(float(x), a.x), 1e-6);
                c += Texel(x, y) * w;
                sum += w;
            }
        }
        c /= sum;
    }
    else
    {
        const float2 f = clamp((float2(id.xy) + 0.5) * float2(sx, sy) - 0.5, 0.0, float2(srcW - 1, srcH - 1));
        const uint2 p = uint2(f), q = min(p + 1, uint2(srcW, srcH) - 1);
        const float2 t = f - float2(p);
        c = lerp(lerp(Texel(p.x, p.y), Texel(q.x, p.y), t.x), lerp(Texel(p.x, q.y), Texel(q.x, q.y), t.x), t.y);
    }
    if (ovW && id.x >= ovX && id.y >= ovY && id.x < ovX + ovW && id.y < ovY + ovH)
    {
        const uint o = ov[(id.y - ovY) * ovW + (id.x - ovX)];
        c = c * ((o >> 24) / 255.0) + float3(o & 255, (o >> 8) & 255, (o >> 16) & 255);
    }
    const uint3 v = min(uint3(c + 0.5), 255);
    img[id.y * tw + id.x] = v.r | (v.g << 8) | (v.b << 16);
    if (wantHist && !(id.x & 3) && !(id.y & 3))
        InterlockedAdd(counters[(77 * v.r + 150 * v.g + 29 * v.b) >> 8], 1);
}

#else
StructuredBuffer<uint> img : register(t0);
StructuredBuffer<Glyph> atlas : register(t1);
StructuredBuffer<float> masks : register(t2);
StructuredBuffer<float> lut : register(t3);
StructuredBuffer<uint> xterm : register(t4);
RWStructuredBuffer<uint> prev : register(u0);
RWStructuredBuffer<uint> cells : register(u1);
RWStructuredBuffer<uint> counters : register(u2);
RWStructuredBuffer<uint> blocks : register(u3);  // one bit per cell, 32 to a word, by row: converted again

uint3 Rgb(uint v) { return uint3(v & 255, (v >> 8) & 255, (v >> 16) & 255); }

uint Pack(uint3 c)
{
    c = min(c, 255);
    if (mode == 0)
        return 0;
    if (mode == 1)
        return xterm[((c.r >> 3) << 10) | ((c.g >> 3) << 5) | (c.b >> 3)];
    if (bits < 8)
    {
        const uint unit = 1u << (8 - bits);
        c = (c & (256 - unit)) | (unit >> 1);
    }
    return c.r | (c.g << 8) | (c.b << 16);
}

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    const uint cell = id.x, k = sw * sh;
    if (cell >= rows * cols)
        return;
    const uint y0 = (cell / cols) * sh, x0 = (cell % cols) * sw;
    uint px[32];
    uint p;
    bool changed = full != 0;
    [loop] for (p = 0; p < k; ++p)
    {
        const uint at = (y0 + p / sw) * tw + x0 + p % sw;
        px[p] = img[at];
        const int3 d = abs(int3(Rgb(px[p])) - int3(Rgb(prev[at])));
        if (max(d.x, max(d.y, d.z)) > int(thr))
            changed = true;
    }
    if (!changed)
        return;
    InterlockedAdd(counters[256], 1);
    InterlockedOr(blocks[(cell / cols) * blockCols + (cell % cols) / 32], 1u << ((cell % cols) & 31));
    float lum[32];
    float lmin = 2, lmax = -1;
    uint3 t = 0;
    [loop] for (p = 0; p < k; ++p)
    {
        prev[(y0 + p / sw) * tw + x0 + p % sw] = px[p];
        const uint3 c = Rgb(px[p]);
        t += c;
        lum[p] = lut[(77 * c.r + 150 * c.g + 29 * c.b) >> 8];
        lmin = min(lmin, lum[p]);
        lmax = max(lmax, lum[p]);
    }
    uint g = 0;
    uint3 fg = 0, bg = 0;

#ifdef PATTERN
    if (dual)
    {
        // best split in two groups along the luminance. Whole numbers: gain = |S1 k - T n1|^2 / (k n1 n0)
        float best = 0;
        [loop] for (uint q = 0; q < k; ++q)
        {
            const float level = lum[q];
            if (level > lmin)
            {
                uint3 s = 0;
                uint n1 = 0, pat = 0;
                [loop] for (p = 0; p < k; ++p)
                    if (lum[p] >= level)
                    {
                        s += Rgb(px[p]);
                        ++n1;
                        pat |= 1u << p;
                    }
                const int3 d = int3(s * k) - int3(t * n1);
                const float gain = float(uint(d.x * d.x + d.y * d.y + d.z * d.z)) / float(k * n1 * (k - n1));
                if (gain > best + 1e-3)
                {
                    best = gain;
                    g = pat;
                }
            }
        }
        if (g == 0)
            fg = bg = t / k;
        else
        {
            uint3 s = 0;
            uint n1 = 0;
            [loop] for (p = 0; p < k; ++p)
                if ((g >> p) & 1)
                {
                    s += Rgb(px[p]);
                    ++n1;
                }
            fg = s / n1;
            bg = (t - s) / (k - n1);
        }
    }
    else
    {
        static const float bayer[16] = { 0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5 };
        const float level = lmax - lmin > 0.1 ? (lmin + lmax) * 0.5 : -1.0;
        uint n1 = 0;
        [loop] for (p = 0; p < k; ++p)
        {
            const uint x = x0 + p % sw, y = y0 + p / sw;
            const bool on = dither ? lum[p] > (bayer[(y & 3) * 4 + (x & 3)] + 0.5) / 16.0 : lum[p] >= level;
            if (on)
            {
                fg += Rgb(px[p]);
                ++n1;
                g |= 1u << p;
            }
        }
        if (lmax < 0.03 || n1 == 0)
        {
            g = 0;
            n1 = 1;
        }
        fg /= n1;
    }
#else
    {
        float tot = 0, best = -1e30;
        [loop] for (p = 0; p < k; ++p)
            tot += lum[p];
        [loop] for (uint i = 0; i < glyphs; ++i)
        {
            float a = 0;
            [loop] for (p = 0; p < k; ++p)
                a += lum[p] * masks[i * k + p];
            const float d = tot - a;
            const float v = dual ? a * a * atlas[i].inv1 + d * d * atlas[i].inv0 : a - atlas[i].m2half;
            if (v > best)
            {
                best = v;
                g = i;
            }
        }
        if (dual)
        {
            uint3 s = 0;
            uint n1 = 0;
            [loop] for (p = 0; p < k; ++p)
                if ((atlas[g].on >> p) & 1)
                {
                    s += Rgb(px[p]);
                    ++n1;
                }
            if (n1 > 0)
                fg = s / n1;
            if (n1 < k)
                bg = (t - s) / (k - n1);
            if (n1 == 0)
                fg = bg;
            if (n1 == k)
                bg = fg;
        }
        else
        {
            const float up = boost > 0 ? 1.0 + boost * (1.0 / max(atlas[g].cov, 0.1) - 1.0) : 1.0;
            fg = uint3(min(float3(t) / float(k) * up, 255.0));
        }
    }
#endif
    cells[cell * 2] = Pack(fg) | ((g & 255) << 24);
    cells[cell * 2 + 1] = (dual ? Pack(bg) : 0) | ((g >> 8) << 24);
}
#endif
"""

VP, UINT, INT = C.c_void_p, C.c_uint32, C.c_int32
USAGE_DEFAULT, USAGE_IMMUTABLE, USAGE_DYNAMIC, USAGE_STAGING = 0, 1, 2, 3
BIND_CB, BIND_SRV, BIND_UAV = 4, 8, 0x80
CPU_WRITE, CPU_READ = 0x10000, 0x20000
MAP_READ, MAP_DISCARD = 1, 4
STRUCTURED = 0x40
GLYPH = np.dtype([("m2half", "f4"), ("inv1", "f4"), ("inv0", "f4"), ("cov", "f4"), ("on", "u4")])
PARAMS = np.dtype([(n, "u4") for n in ("rows", "cols", "sw", "sh", "srcW", "srcH", "channels", "swapRB", "tw", "th", "full", "thr",
                                       "mode", "dual", "dither", "bits", "glyphs", "wantHist", "area", "blockCols")]
                  + [(n, "f4") for n in ("boost", "sx", "sy", "pad1")]
                  + [(n, "u4") for n in ("ovX", "ovY", "ovW", "ovH")])


class BUFFER_DESC(C.Structure):
    _fields_ = [(n, UINT) for n in ("size", "usage", "bind", "cpu", "misc", "stride")]


class SUBRESOURCE(C.Structure):  # initial data, and what Map returns
    _fields_ = [("data", VP), ("row", UINT), ("depth", UINT)]


class ADAPTER_DESC(C.Structure):
    _fields_ = [("name", C.c_wchar * 128), ("vendor", UINT), ("device", UINT), ("subsys", UINT), ("revision", UINT),
                ("video", C.c_size_t), ("system", C.c_size_t), ("shared", C.c_size_t), ("luid", C.c_int64), ("flags", UINT)]


def _method(index, res, *types):
    proto = C.WINFUNCTYPE(res, VP, *types)

    def call(obj, *args):
        table = C.cast(obj, C.POINTER(C.POINTER(VP)))[0]
        return proto(table[index])(obj, *args)
    return call


PV = C.POINTER(VP)
_release = _method(2, UINT)
_enum_adapters = _method(12, INT, UINT, PV)                # IDXGIFactory1
_adapter_desc = _method(10, C.HRESULT, C.POINTER(ADAPTER_DESC))  # IDXGIAdapter1
_create_buffer = _method(3, C.HRESULT, C.POINTER(BUFFER_DESC), VP, PV)  # ID3D11Device
_create_srv = _method(7, C.HRESULT, VP, VP, PV)
_create_uav = _method(8, C.HRESULT, VP, VP, PV)
_create_cs = _method(18, C.HRESULT, VP, C.c_size_t, VP, PV)
_map = _method(14, C.HRESULT, VP, UINT, UINT, UINT, C.POINTER(SUBRESOURCE))  # ID3D11DeviceContext
_unmap = _method(15, None, VP, UINT)
_dispatch = _method(41, None, UINT, UINT, UINT)
_copy = _method(47, None, VP, VP)
_update = _method(48, None, VP, UINT, VP, VP, UINT, UINT)
_clear_uav = _method(51, None, VP, C.POINTER(UINT * 4))
_cs_srvs = _method(67, None, UINT, UINT, PV)
_cs_uavs = _method(68, None, UINT, UINT, PV, VP)
_cs_shader = _method(69, None, VP, VP, UINT)
_cs_cbs = _method(71, None, UINT, UINT, PV)
_qi = _method(0, C.HRESULT, C.c_char_p, PV)                 # IUnknown::QueryInterface
_create_tex2d = _method(5, C.HRESULT, VP, VP, PV)           # ID3D11Device::CreateTexture2D
_open_shared1 = _method(48, C.HRESULT, VP, C.c_char_p, PV)  # ID3D11Device1::OpenSharedResource1
_tex_desc = _method(10, None, VP)                           # ID3D11Texture2D::GetDesc
_blob_data = _method(3, VP)
_blob_size = _method(4, C.c_size_t)


def compile_shader(defines):
    """Bytecode. Does not need a card."""
    class MACRO(C.Structure):
        _fields_ = [("name", C.c_char_p), ("value", C.c_char_p)]
    macros = (MACRO * (len(defines) + 1))(*[MACRO(d.encode(), b"1") for d in defines])
    code, err = VP(), VP()
    text = HLSL.encode()
    fn = C.WinDLL("d3dcompiler_47").D3DCompile
    fn.argtypes = [C.c_char_p, C.c_size_t, C.c_char_p, VP, VP, C.c_char_p, C.c_char_p, UINT, UINT, PV, PV]
    fn.restype = INT
    hr = fn(text, len(text), b"termrender", C.cast(macros, VP), None, b"main", b"cs_5_0", 1 << 15, 0, C.byref(code), C.byref(err))
    if hr < 0:
        raise OSError(C.string_at(_blob_data(err), _blob_size(err)).decode(errors="replace") if err else f"D3DCompile {hr:#x}")
    data = C.string_at(_blob_data(code), _blob_size(code))
    _release(code)
    if err:
        _release(err)  # warnings
    return data


def _on_battery():
    status = (C.c_ubyte * 12)()  # SYSTEM_POWER_STATUS: the first byte is the AC line
    return bool(C.WinDLL("kernel32").GetSystemPowerStatus(C.byref(status))) and status[0] == 0


def _adapters():
    """[(name, IDXGIAdapter1)] of real cards, the one with most memory first; the caller releases them."""
    factory = VP()
    iid = uuid.UUID("770aae78-f26f-4dba-a829-253c83d1b387").bytes_le  # IDXGIFactory1
    fn = C.WinDLL("dxgi").CreateDXGIFactory1
    fn.argtypes, fn.restype = [C.c_char_p, PV], C.HRESULT
    fn(iid, C.byref(factory))
    found, i = [], 0
    while True:
        a = VP()
        if _enum_adapters(factory, i, C.byref(a)) < 0:
            break
        i += 1
        d = ADAPTER_DESC()
        _adapter_desc(a, C.byref(d))
        same = (d.name, d.vendor, d.device, d.subsys, d.revision, d.video)
        # software, or the same card again (virtual displays repeat it)
        if d.flags & 2 or d.vendor == 0x1414 or any(s == same for s, _, _ in found):
            _release(a)
        else:
            found.append((same, d.name, a))
    _release(factory)
    found.sort(key=lambda f: f[0][5], reverse=True)
    return [(name, a) for _, name, a in found]


def adapters():
    """Names of the cards that can be used."""
    out = []
    for name, a in _adapters():
        out.append(name)
        _release(a)
    return out


class GpuBackend:
    """Raises OSError when there is no card (or it is lost while working)."""

    def __init__(self, font=None, adapter=None, prefer=None):
        self._font = font
        self.key = self.atlas = None
        self._objects = []      # everything to release, in order
        self._grid_objects = []
        self._atlas_objects = []
        self._src_objects = []
        self._src_size = 0
        self._tex_objects = []  # our copy of the last SharedTexture and its view
        self._tex_key = None
        self._tex_srv = None
        self._shared_last = None     # the SharedTexture that copy is of
        self._shared_pending = None  # given back once the card has done the copy
        self.takes_shared = False    # SharedTexture straight from the card (when it lives on ours)
        self.overlay = None          # set_overlay(): laid over the scaled picture by the scaling shader
        self._ov_objects = []
        self._ov_srv = None
        self._ov_id = None
        self._ov_size = 0
        self._lut = None
        self._dirty = True
        self._last = None
        self.times = {}         # last frame, ms: up, wait (for the card), unpack
        self.rows = self.cols = 0
        if os.name != "nt":
            raise OSError("Direct3D solo está en Windows")
        want = os.environ.get("TERMRENDER_GPU") if adapter is None else adapter
        found = _adapters()
        try:
            if not found:
                raise OSError("no hay ninguna GPU")
            # `prefer`: "big", "small" or nothing in particular
            pick = len(found) - 1 if _on_battery() or prefer == "small" else 0
            self.choices = 1 if want not in (None, "") or _on_battery() else len(found)
            self.prefer = prefer
            if want not in (None, ""):
                match = [i for i, (n, _) in enumerate(found) if str(want) == str(i) or (not str(want).isdigit() and str(want).lower() in n.lower())]
                if not match:
                    raise OSError(f"no hay ninguna GPU {want!r}; hay {[n for n, _ in found]}")
                pick = match[0]
            self.adapter = found[pick][0]
            fn = C.WinDLL("d3d11").D3D11CreateDevice
            fn.argtypes = [VP, UINT, VP, UINT, VP, UINT, UINT, PV, VP, PV]
            fn.restype = C.HRESULT
            level = UINT(0xB000)
            self._dev, self._ctx = VP(), VP()
            fn(found[pick][1], 0, None, 0, C.byref(level), 1, 7, C.byref(self._dev), None, C.byref(self._ctx))
        finally:
            for _, a in found:
                _release(a)
        self._objects += [self._ctx, self._dev]
        self.name = "gpu"
        try:
            self._dev1 = VP()
            try:
                _qi(self._dev, IID_DEVICE1, C.byref(self._dev1))  # to open shared textures
                self._objects.insert(0, self._dev1)
                self.takes_shared = True
            except OSError:
                self._dev1 = None
            self._scale = self._shader(["SCALE"])
            self._scale_tex = self._shader(["SCALE", "TEXSRC"])
            self._convert = {"pattern": self._shader(["PATTERN"]), "glyph": self._shader([])}
            self._cb = self._buffer(PARAMS.itemsize, USAGE_DEFAULT, BIND_CB, keep=self._objects)
            self._lut_buf = self._buffer(256 * 4, USAGE_DEFAULT, BIND_SRV, stride=4, keep=self._objects)
            self._lut_srv = self._view(_create_srv, self._lut_buf, self._objects)
            x = self._buffer(0, USAGE_IMMUTABLE, BIND_SRV, stride=4, data=XTERM_LUT.astype(np.uint32), keep=self._objects)
            self._xterm_srv = self._view(_create_srv, x, self._objects)
            self._count = self._buffer(257 * 4, USAGE_DEFAULT, BIND_UAV, stride=4, keep=self._objects)
            self._count_uav = self._view(_create_uav, self._count, self._objects)
            self._count_read = self._buffer(257 * 4, USAGE_STAGING, 0, cpu=CPU_READ, keep=self._objects)
        except Exception:
            self.close()
            raise

    @staticmethod
    def warmup():
        pass

    # ---- objects
    def _buffer(self, size, usage, bind, cpu=0, stride=0, data=None, keep=None):
        if data is not None:
            data = np.ascontiguousarray(data)
            size = data.nbytes
        d = BUFFER_DESC(size, usage, bind, cpu, STRUCTURED if stride else 0, stride)
        init = SUBRESOURCE(data.ctypes.data, 0, 0) if data is not None else None
        b = VP()
        _create_buffer(self._dev, C.byref(d), C.byref(init) if init else None, C.byref(b))
        keep.append(b)
        return b

    def _view(self, make, res, keep):
        v = VP()
        make(self._dev, res, None, C.byref(v))
        keep.append(v)
        return v

    def _shader(self, defines):
        code = compile_shader(defines)
        s = VP()
        _create_cs(self._dev, C.cast(C.c_char_p(code), VP), len(code), None, C.byref(s))
        self._objects.insert(0, s)
        return s

    @staticmethod
    def _free(objects):
        for o in objects:
            if o:
                _release(o)
        objects.clear()

    def close(self):
        if self._shared_pending is not None:
            self._shared_pending.done()
            self._shared_pending = None
        for group in (self._tex_objects, self._src_objects, self._grid_objects, self._atlas_objects, self._objects):
            self._free(group)

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    # ---- same interface as CpuBackend
    def configure(self, charset, dual, glyphs):
        key = (charset, dual, glyphs if charset == "ascii" else None)
        if self.key == key:
            return
        a = self.atlas = build_atlas(charset, dual, find_font(self._font) if charset == "ascii" else None, glyphs)
        self.key = key
        n, k = a.M.shape
        table = np.zeros(n, GLYPH)
        table["m2half"], table["inv1"], table["inv0"], table["cov"] = a.m2half, a.inv1, a.inv0, a.cov
        table["on"] = (a.mbin.astype(np.uint32) << np.arange(k, dtype=np.uint32)).sum(1, dtype=np.uint32)
        self._free(self._atlas_objects)
        t = self._buffer(0, USAGE_IMMUTABLE, BIND_SRV, stride=GLYPH.itemsize, data=table, keep=self._atlas_objects)
        m = self._buffer(0, USAGE_IMMUTABLE, BIND_SRV, stride=4, data=a.M.astype(np.float32), keep=self._atlas_objects)
        self._atlas_srv = self._view(_create_srv, t, self._atlas_objects)
        self._mask_srv = self._view(_create_srv, m, self._atlas_objects)

    @property
    def sample(self):
        return self.atlas.sw, self.atlas.sh

    def reset(self, rows, cols):
        self.rows, self.cols = rows, cols
        sw, sh = self.sample
        keep, pixels, n = self._grid_objects, rows * sh * cols * sw, rows * cols
        self._free(keep)
        img = self._buffer(pixels * 4, USAGE_DEFAULT, BIND_SRV | BIND_UAV, stride=4, keep=keep)
        self._img_srv, self._img_uav = self._view(_create_srv, img, keep), self._view(_create_uav, img, keep)
        prev = self._buffer(pixels * 4, USAGE_DEFAULT, BIND_UAV, stride=4, keep=keep)
        self._prev_uav = self._view(_create_uav, prev, keep)
        self._cells = self._buffer(n * 8, USAGE_DEFAULT, BIND_UAV, stride=4, keep=keep)
        self._cells_uav = self._view(_create_uav, self._cells, keep)
        self._cells_read = self._buffer(n * 8, USAGE_STAGING, 0, cpu=CPU_READ, keep=keep)
        # which cells were converted again, one bit each (the encoder compares and unpacks only those)
        self._nblk = (cols + 31) // 32
        self._blocks = self._buffer(rows * self._nblk * 4, USAGE_DEFAULT, BIND_UAV, stride=4, keep=keep)
        self._blocks_uav = self._view(_create_uav, self._blocks, keep)
        self._blocks_read = self._buffer(rows * self._nblk * 4, USAGE_STAGING, 0, cpu=CPU_READ, keep=keep)
        self.blocks = None
        self._dirty = True
        self._last = None
        # what is handed over, in turns (new memory for every frame cost more than filling it)
        self._ring = [(np.empty((rows, cols), np.int32), np.empty((rows, cols, 3), np.uint8), np.empty((rows, cols, 3), np.uint8))
                      for _ in range(RING)]
        self._turn = 0
        self._hist = self._ema = None
        self._levels = (0.0, 1.0)

    def prepare(self, frame, fmt, size):
        """Nothing to do here: the card scales. Only a frame that is one block of memory.
        A SharedTexture is copied on the card (no trip through the CPU) when it lives on ours; otherwise it
        is read back once, and from then on all of them (they keep coming from the same card)."""
        if isinstance(frame, SharedTexture):
            if frame is self._shared_last and self._tex_srv is not None:
                return "tex", frame  # the same frame again (refresh): our copy is still there
            if self.takes_shared and frame.alive:
                try:
                    self._copy_shared(frame)
                    return "tex", frame
                except OSError:
                    self.takes_shared = False  # it lives on another card
            arr = frame.to_numpy()
            frame.done()
            return np.ascontiguousarray(arr), "bgra"
        return np.ascontiguousarray(frame, dtype=np.uint8), fmt

    def set_overlay(self, snap):
        """An OverlaySnap (renderer.set_overlay) or None. Uploaded to the card only when it is another one."""
        self.overlay = snap

    def _upload_overlay(self):
        snap = self.overlay
        if snap is None or snap.id == self._ov_id:
            return
        data = snap.packed
        if data.nbytes > self._ov_size:
            self._free(self._ov_objects)
            self._ov_size = max(data.nbytes, 64 * 1024)
            self._ov_buf = self._buffer(self._ov_size, USAGE_DYNAMIC, BIND_SRV, cpu=CPU_WRITE, stride=4,
                                        keep=self._ov_objects)
            self._ov_srv = self._view(_create_srv, self._ov_buf, self._ov_objects)
        m = SUBRESOURCE()
        _map(self._ctx, self._ov_buf, 0, MAP_DISCARD, 0, C.byref(m))
        C.memmove(m.data, data.ctypes.data, data.nbytes)
        _unmap(self._ctx, self._ov_buf, 0)
        self._ov_id = snap.id

    def _copy_shared(self, frame):
        """Opens the shared texture on our card and copies it into ours (on the card)."""
        tex = VP()
        _open_shared1(self._dev1, C.c_void_p(frame.handle), IID_TEX2D, C.byref(tex))
        try:
            d = TEX2D_DESC()
            _tex_desc(tex, C.byref(d))
            key = (d.width, d.height, d.format)
            if key != self._tex_key:
                self._free(self._tex_objects)
                self._tex_srv = None
                own = TEX2D_DESC(d.width, d.height, 1, 1, d.format, 1, 0, USAGE_DEFAULT, BIND_SRV, 0, 0)
                t = VP()
                _create_tex2d(self._dev, C.byref(own), None, C.byref(t))
                self._tex_objects.append(t)
                self._tex_srv = self._view(_create_srv, t, self._tex_objects)
                self._tex_key = key
            _copy(self._ctx, self._tex_objects[0], tex)
        finally:
            _release(tex)
        if self._shared_pending is not None and self._shared_pending is not frame:
            self._shared_pending.done()
        self._shared_last = self._shared_pending = frame

    def _auto_levels(self, full, pattern_dual, st):
        """Like the CPU's, with the histogram of the previous frame (this one's is still on the card)."""
        if st["levels"] and not pattern_dual:
            if self._hist is not None and self._hist.sum():
                cum = np.cumsum(self._hist)
                lo, hi = (np.searchsorted(cum, cum[-1] * f) / 255.0 for f in (0.02, 0.98))
                if hi - lo < 0.1:  # nearly flat frame: do not amplify noise
                    mid = (lo + hi) / 2
                    lo, hi = max(0.0, mid - 0.05), min(1.0, mid + 0.05)
                e = self._ema
                self._ema = lo, hi = (lo, hi) if e is None else (e[0] * 0.8 + lo * 0.2, e[1] * 0.8 + hi * 0.2)
                if abs(lo - self._levels[0]) > 0.02 or abs(hi - self._levels[1]) > 0.02:
                    self._levels = (lo, hi)
                    return True
        elif self._levels != (0.0, 1.0):
            self._levels = (0.0, 1.0)
            return True
        return full

    def convert(self, prepared, st, mode, full):
        frame, fmt = prepared
        on_card = isinstance(frame, str)  # ("tex", SharedTexture): already in our texture
        if on_card:
            frame, fmt = fmt, "rgb"       # the texture's view gives RGB
        a, rows, cols, ctx = self.atlas, self.rows, self.cols, self._ctx
        sw, sh = a.sw, a.sh
        h, w = frame.shape[:2]
        ch = 1 if frame.ndim == 2 else frame.shape[2]
        tw, th = cols * sw, rows * sh
        dual = bool(st["dual"] and mode != MODE_MONO)
        pattern = a.kind == "pattern"
        full = self._auto_levels(full or self._dirty, pattern and dual, st)

        # ---- up
        t0 = time.perf_counter()
        if not on_card:
            size = (frame.nbytes + 3) & ~3
            if size != self._src_size:
                self._free(self._src_objects)
                self._src = self._buffer(size, USAGE_DYNAMIC, BIND_SRV, cpu=CPU_WRITE, stride=4, keep=self._src_objects)
                self._src_srv = self._view(_create_srv, self._src, self._src_objects)
                self._src_size = size
            m = SUBRESOURCE()
            _map(ctx, self._src, 0, MAP_DISCARD, 0, C.byref(m))
            C.memmove(m.data, frame.ctypes.data, frame.nbytes)
            _unmap(ctx, self._src, 0)
        lut = make_lut(st, mode, *self._levels, a.max_density if (not pattern and not dual) else 1.0)
        if self._lut is None or not np.array_equal(lut, self._lut):
            self._lut = np.ascontiguousarray(lut)
            _update(ctx, self._lut_buf, 0, None, self._lut.ctypes.data, 0, 0)
        want_hist = bool(st["levels"]) and not (pattern and dual)
        snap = self.overlay if self.overlay is not None and self.overlay.size == (tw, th) else None
        if snap is not None:
            self._upload_overlay()
        p = np.zeros(1, PARAMS)
        for k, v in (("rows", rows), ("cols", cols), ("sw", sw), ("sh", sh), ("srcW", w), ("srcH", h), ("channels", ch),
                     ("swapRB", fmt in ("bgr", "bgra")), ("tw", tw), ("th", th), ("full", full), ("thr", int(st["tile_thr"])),
                     ("mode", mode), ("dual", dual), ("dither", bool(st["dither"])), ("bits", int(st["quant"])),
                     ("glyphs", len(a.chars)), ("wantHist", want_hist), ("area", tw <= w and th <= h),
                     ("boost", float(st["boost"])), ("sx", w / tw), ("sy", h / th), ("blockCols", self._nblk)):
            p[k] = v
        if snap is not None:
            y0, y1, x0, x1 = snap.box
            p["ovX"], p["ovY"], p["ovW"], p["ovH"] = x0, y0, x1 - x0, y1 - y0
        _update(ctx, self._cb, 0, None, p.ctypes.data, 0, 0)

        # ---- work
        t1 = time.perf_counter()
        _clear_uav(ctx, self._count_uav, C.byref((UINT * 4)()))
        _clear_uav(ctx, self._blocks_uav, C.byref((UINT * 4)()))
        _cs_cbs(ctx, 0, 1, (VP * 1)(self._cb.value))
        srvs = [self._tex_srv if on_card else self._src_srv] + ([self._ov_srv] if snap is not None else [])
        self._run(self._scale_tex if on_card else self._scale, srvs, [self._img_uav, self._count_uav],
                  (tw + 7) // 8, (th + 7) // 8)
        self._run(self._convert[a.kind], [self._img_srv, self._atlas_srv, self._mask_srv, self._lut_srv, self._xterm_srv],
                  [self._prev_uav, self._cells_uav, self._count_uav, self._blocks_uav], (rows * cols + 63) // 64, 1)
        _copy(ctx, self._count_read, self._count)
        _copy(ctx, self._cells_read, self._cells)
        _copy(ctx, self._blocks_read, self._blocks)

        # ---- down
        n = rows * cols
        counts = self._read(self._count_read, 257)  # waits for the card
        t2 = time.perf_counter()
        if self._shared_pending is not None:  # the copy is done too: the owner can have its texture back
            self._shared_pending.done()
            self._shared_pending = None
        self._hist = counts[:256].astype(np.int64) if want_hist else None
        converted = int(counts[256])
        self.blocks = self._read(self._blocks_read, rows * self._nblk).reshape(rows, self._nblk)
        if converted or self._last is None:
            use_threads(LIGHT_THREADS)
            self._turn = (self._turn + 1) % RING
            self._last = self._ring[self._turn]
            m = SUBRESOURCE()
            _map(ctx, self._cells_read, 0, MAP_READ, 0, C.byref(m))
            try:
                # all cells: picking only the ones converted again (copying the rest from the previous frame) measured
                # no faster, both are bound by memory (tests/test_blocks.py, 2026-12-04)
                unpack(np.ctypeslib.as_array(C.cast(m.data, C.POINTER(UINT)), (n * 2,)), *self._last, len(a.chars) > 256)
            finally:
                _unmap(ctx, self._cells_read, 0)
        self._dirty = False
        t3 = time.perf_counter()
        self.times = {"up": (t1 - t0) * 1000, "wait": (t2 - t1) * 1000, "unpack": (t3 - t2) * 1000}
        return (*self._last, converted)

    def _run(self, shader, srvs, uavs, x, y):
        ctx = self._ctx
        _cs_shader(ctx, shader, None, 0)
        _cs_srvs(ctx, 0, len(srvs), (VP * len(srvs))(*[v.value for v in srvs]))
        _cs_uavs(ctx, 0, len(uavs), (VP * len(uavs))(*[v.value for v in uavs]), None)
        _dispatch(ctx, x, y, 1)
        # what this pass wrote is read by the next one: it cannot stay bound
        _cs_uavs(ctx, 0, len(uavs), (VP * len(uavs))(), None)
        _cs_srvs(ctx, 0, len(srvs), (VP * len(srvs))())

    def _read(self, buf, count):
        m = SUBRESOURCE()
        _map(self._ctx, buf, 0, MAP_READ, 0, C.byref(m))  # waits for the card, without the GIL
        try:
            return np.ctypeslib.as_array(C.cast(m.data, C.POINTER(UINT)), (count,)).copy()
        finally:
            _unmap(self._ctx, buf, 0)
