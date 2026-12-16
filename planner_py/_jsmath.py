"""V8（Node 22）Math.log / Math.pow 的逐位移植（fdlibm 算法，见 v8/src/base/ieee754.cc）。

C 库的 log/pow 是正确舍入的，V8 的 fdlibm 版本偶有末位差异；为了让 TPOT 与 JS 逐位一致，
同步抖动与等待集合的计算使用这里的实现。
"""
import math
import struct

_pack_d = struct.Struct('<d').pack
_unpack_d = struct.Struct('<d').unpack
_pack_q = struct.Struct('<Q').pack
_unpack_q = struct.Struct('<Q').unpack


def _bits(d):
    return _unpack_q(_pack_d(d))[0]


def _from_bits(b):
    return _unpack_d(_pack_q(b & 0xFFFFFFFFFFFFFFFF))[0]


def _i32(v):
    v &= 0xFFFFFFFF
    return v - 0x100000000 if v & 0x80000000 else v


def _words(d):
    b = _bits(d)
    return _i32(b >> 32), b & 0xFFFFFFFF


def _high(d):
    return _i32(_bits(d) >> 32)


def _set_high(d, v):
    return _from_bits((_bits(d) & 0xFFFFFFFF) | ((v & 0xFFFFFFFF) << 32))


def _set_low(d, v):
    return _from_bits((_bits(d) & 0xFFFFFFFF00000000) | (v & 0xFFFFFFFF))


_LN2_HI = 6.93147180369123816490e-01
_LN2_LO = 1.90821492927058770002e-10
_TWO54 = 1.80143985094819840000e+16
_LG1 = 6.666666666666735130e-01
_LG2 = 3.999999999940941908e-01
_LG3 = 2.857142874366239149e-01
_LG4 = 2.222219843214978396e-01
_LG5 = 1.818357216161805012e-01
_LG6 = 1.531383769920937332e-01
_LG7 = 1.479819860511658591e-01


def log(x):
    x = float(x)
    hx, lx = _words(x)
    k = 0
    if hx < 0x00100000:
        if ((hx & 0x7FFFFFFF) | lx) == 0:
            return -math.inf
        if hx < 0:
            return math.nan
        k -= 54
        x *= _TWO54
        hx = _high(x)
    if hx >= 0x7FF00000:
        return x + x
    k += (hx >> 20) - 1023
    hx &= 0x000FFFFF
    i = (hx + 0x95F64) & 0x100000
    x = _set_high(x, hx | (i ^ 0x3FF00000))
    k += i >> 20
    f = x - 1.0
    if (0x000FFFFF & (2 + hx)) < 3:
        if f == 0.0:
            if k == 0:
                return 0.0
            dk = float(k)
            return dk * _LN2_HI + dk * _LN2_LO
        R = f * f * (0.5 - 0.33333333333333333 * f)
        if k == 0:
            return f - R
        dk = float(k)
        return dk * _LN2_HI - ((R - dk * _LN2_LO) - f)
    s = f / (2.0 + f)
    dk = float(k)
    z = s * s
    i = hx - 0x6147A
    w = z * z
    j = 0x6B851 - hx
    t1 = w * (_LG2 + w * (_LG4 + w * _LG6))
    t2 = z * (_LG1 + w * (_LG3 + w * (_LG5 + w * _LG7)))
    i |= j
    R = t2 + t1
    if i > 0:
        hfsq = 0.5 * f * f
        if k == 0:
            return f - (hfsq - s * (hfsq + R))
        return dk * _LN2_HI - ((hfsq - (s * (hfsq + R) + dk * _LN2_LO)) - f)
    if k == 0:
        return f - s * (f - R)
    return dk * _LN2_HI - ((s * (f - R) - dk * _LN2_LO) - f)


_BP = (1.0, 1.5)
_DP_H = (0.0, 5.84962487220764160156e-01)
_DP_L = (0.0, 1.35003920212974897128e-08)
_TWO53 = 9007199254740992.0
_HUGE = 1.0e300
_TINY = 1.0e-300
_L1 = 5.99999999999994648725e-01
_L2 = 4.28571428578550184252e-01
_L3 = 3.33333329818377432918e-01
_L4 = 2.72728123808534006489e-01
_L5 = 2.30660745775561754067e-01
_L6 = 2.06975017800338417784e-01
_P1 = 1.66666666666666019037e-01
_P2 = -2.77777777770155933842e-03
_P3 = 6.61375632143793436117e-05
_P4 = -1.65339022054652515390e-06
_P5 = 4.13813679705723846039e-08
_LG2C = 6.93147180559945286227e-01
_LG2_H = 6.93147182464599609375e-01
_LG2_L = -1.90465429995776804525e-09
_OVT = 8.0085662595372944372e-0017
_CP = 9.61796693925975554329e-01
_CP_H = 9.61796700954437255859e-01
_CP_L = -7.02846165095275826516e-09
_IVLN2 = 1.44269504088896338700e+00
_IVLN2_H = 1.44269502162933349609e+00
_IVLN2_L = 1.92596299112661746887e-08


def _overflow(s):
    return s * math.inf


def pow(x, y):  # noqa: A001  (mirrors Math.pow)
    x, y = float(x), float(y)
    hx, lx = _words(x)
    hy, ly = _words(y)
    ix = hx & 0x7fffffff
    iy = hy & 0x7fffffff
    if (iy | ly) == 0:
        return 1.0
    if ix > 0x7ff00000 or (ix == 0x7ff00000 and lx != 0) or iy > 0x7ff00000 or (iy == 0x7ff00000 and ly != 0):
        return x + y
    yisint = 0
    if hx < 0:
        if iy >= 0x43400000:
            yisint = 2
        elif iy >= 0x3ff00000:
            k = (iy >> 20) - 0x3ff
            if k > 20:
                j = ly >> (52 - k)
                if ((j << (52 - k)) & 0xFFFFFFFF) == ly:
                    yisint = 2 - (j & 1)
            elif ly == 0:
                j = iy >> (20 - k)
                if (j << (20 - k)) == iy:
                    yisint = 2 - (j & 1)
    if ly == 0:
        if iy == 0x7ff00000:
            if ((ix - 0x3ff00000) | lx) == 0:
                return y - y
            if ix >= 0x3ff00000:
                return y if hy >= 0 else 0.0
            return -y if hy < 0 else 0.0
        if iy == 0x3ff00000:
            if hy < 0:
                return 1.0 / x if x != 0 else math.copysign(math.inf, x)
            return x
        if hy == 0x40000000:
            return x * x
        if hy == 0x3fe00000 and hx >= 0:
            return math.sqrt(x)
    ax = abs(x)
    if lx == 0:
        if ix == 0x7ff00000 or ix == 0 or ix == 0x3ff00000:
            z = ax
            if hy < 0:
                z = 1.0 / z if z != 0 else math.inf
            if hx < 0:
                if ((ix - 0x3ff00000) | yisint) == 0:
                    z = math.nan
                elif yisint == 1:
                    z = -z
            return z
    n = (hx >> 31) + 1
    if (n | yisint) == 0:
        return math.nan
    s = 1.0
    if (n | (yisint - 1)) == 0:
        s = -1.0
    if iy > 0x41e00000:
        if iy > 0x43f00000:
            if ix <= 0x3fefffff:
                return math.inf if hy < 0 else 0.0
            if ix >= 0x3ff00000:
                return math.inf if hy > 0 else 0.0
        if ix < 0x3fefffff:
            return _overflow(s) if hy < 0 else s * 0.0
        if ix > 0x3ff00000:
            return _overflow(s) if hy > 0 else s * 0.0
        t = ax - 1.0
        w = (t * t) * (0.5 - t * (0.3333333333333333333333 - t * 0.25))
        u = _IVLN2_H * t
        v = t * _IVLN2_L - w * _IVLN2
        t1 = _set_low(u + v, 0)
        t2 = v - (t1 - u)
    else:
        n = 0
        if ix < 0x00100000:
            ax *= _TWO53
            n -= 53
            ix = _high(ax)
        n += (ix >> 20) - 0x3ff
        j = ix & 0x000fffff
        ix = j | 0x3ff00000
        if j <= 0x3988E:
            k = 0
        elif j < 0xBB67A:
            k = 1
        else:
            k = 0
            n += 1
            ix -= 0x00100000
        ax = _set_high(ax, ix)
        u = ax - _BP[k]
        v = 1.0 / (ax + _BP[k])
        ss = u * v
        s_h = _set_low(ss, 0)
        t_h = _set_high(0.0, ((ix >> 1) | 0x20000000) + 0x00080000 + (k << 18))
        t_l = ax - (t_h - _BP[k])
        s_l = v * ((u - s_h * t_h) - s_h * t_l)
        s2 = ss * ss
        r = s2 * s2 * (_L1 + s2 * (_L2 + s2 * (_L3 + s2 * (_L4 + s2 * (_L5 + s2 * _L6)))))
        r += s_l * (s_h + ss)
        s2 = s_h * s_h
        t_h = _set_low(3.0 + s2 + r, 0)
        t_l = r - ((t_h - 3.0) - s2)
        u = s_h * t_h
        v = s_l * t_h + t_l * ss
        p_h = _set_low(u + v, 0)
        p_l = v - (p_h - u)
        z_h = _CP_H * p_h
        z_l = _CP_L * p_h + p_l * _CP + _DP_L[k]
        t = float(n)
        t1 = _set_low(((z_h + z_l) + _DP_H[k]) + t, 0)
        t2 = z_l - (((t1 - t) - _DP_H[k]) - z_h)
    y1 = _set_low(y, 0)
    p_l = (y - y1) * t1 + y * t2
    p_h = y1 * t1
    z = p_l + p_h
    j, i = _words(z)
    if j >= 0x40900000:
        if ((j - 0x40900000) | i) != 0:
            return _overflow(s)
        if p_l + _OVT > z - p_h:
            return _overflow(s)
    elif (j & 0x7fffffff) >= 0x4090cc00:
        if ((_i32(j - 0xc090cc00)) | i) != 0:
            return s * 0.0
        if p_l <= z - p_h:
            return s * 0.0
    i = j & 0x7fffffff
    k = (i >> 20) - 0x3ff
    n = 0
    if i > 0x3fe00000:
        n = _i32(j + (0x00100000 >> (k + 1)))
        k = ((n & 0x7fffffff) >> 20) - 0x3ff
        t = _set_high(0.0, n & ~(0x000fffff >> k))
        n = ((n & 0x000fffff) | 0x00100000) >> (20 - k)
        if j < 0:
            n = -n
        p_h -= t
    t = _set_low(p_l + p_h, 0)
    u = t * _LG2_H
    v = (p_l - (t - p_h)) * _LG2C + t * _LG2_L
    z = u + v
    w = v - (z - u)
    t = z * z
    t1 = z - t * (_P1 + t * (_P2 + t * (_P3 + t * (_P4 + t * _P5))))
    r = (z * t1) / ((t1 - 2.0) - (w + z * w))
    z = 1.0 - (r - z)
    j = _high(z)
    j = _i32(j + ((n << 20) & 0xFFFFFFFF))
    if (j >> 20) <= 0:
        z = math.ldexp(z, n)
    else:
        z = _set_high(z, _high(z) + ((n << 20) & 0xFFFFFFFF))
    return s * z
