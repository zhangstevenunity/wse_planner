"""让移植结果与 JavaScript 数值语义逐位一致的小工具。"""
import json
import math

MAX_SAFE = 2 ** 53 - 1
INF = math.inf


def is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def is_safe_int(x):
    """Number.isSafeInteger：接受整数值的 float。"""
    if not is_num(x):
        return False
    if isinstance(x, float):
        if not math.isfinite(x) or not x.is_integer():
            return False
    return abs(x) <= MAX_SAFE


def is_integer(x):
    """Number.isInteger。"""
    if not is_num(x):
        return False
    if isinstance(x, float):
        return math.isfinite(x) and x.is_integer()
    return True


def is_finite(x):
    return is_num(x) and math.isfinite(x)


def num(x):
    """把整数值的 float 规整成 int（JS 不区分两者）。"""
    if isinstance(x, float) and x.is_integer() and abs(x) <= MAX_SAFE:
        return int(x)
    return x


def div(a, b):
    """JS 的 a / b：整除时返回 int，便于后续作形状或下标。"""
    if isinstance(a, int) and isinstance(b, int) and b and a % b == 0:
        return a // b
    return a / b


def floor(x):
    return math.floor(x)


def ceil(x):
    return math.ceil(x)


def js_round(x):
    """Math.round：.5 向 +∞ 舍入。"""
    return math.floor(x + 0.5)


def jmax(*xs):
    """Math.max：空参数为 -Infinity，任何 NaN 结果为 NaN。"""
    if not xs:
        return -INF
    m = -INF
    for x in xs:
        if x != x:
            return math.nan
        if x > m:
            m = x
    return m


def jmin(*xs):
    if not xs:
        return INF
    m = INF
    for x in xs:
        if x != x:
            return math.nan
        if x < m:
            m = x
    return m


def jsum(xs):
    total = 0
    for x in xs:
        total = total + x
    return total


def imul(a, b):
    """Math.imul：32 位有符号乘法。"""
    r = (a * b) & 0xFFFFFFFF
    return r - 0x100000000 if r & 0x80000000 else r


def log2_is_int(n):
    return is_safe_int(n) and n > 0 and (n & (n - 1)) == 0 if isinstance(n, int) else (
        is_safe_int(n) and n > 0 and is_integer(math.log2(n)))


def stringify(value):
    """JSON.stringify 的紧凑形式（只用于缓存键，保证同值同键）。"""
    return json.dumps(_plain(value), separators=(',', ':'), ensure_ascii=False)


def _plain(v):
    if isinstance(v, float):
        if not math.isfinite(v):
            return None
        return num(v)
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items() if x is not UNDEFINED}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v


class _Undefined:
    def __repr__(self):
        return 'undefined'

    def __bool__(self):
        return False


UNDEFINED = _Undefined()


def to_json(value, indent=None):
    """JSON.stringify(value, null, indent)：Infinity/NaN → null，整数值 float 写成整数。"""
    return json.dumps(_plain(value), indent=indent, ensure_ascii=False)


def to_fixed(x, digits=1):
    """Number.prototype.toFixed：按二进制精确值、两侧等距时取远离零者（与 JS 一致）。"""
    from decimal import Decimal, ROUND_HALF_UP
    if x != x:
        return 'NaN'
    if x in (math.inf, -math.inf):
        return 'Infinity' if x > 0 else '-Infinity'
    q = Decimal(1).scaleb(-digits)
    s = format(Decimal(x).quantize(q, rounding=ROUND_HALF_UP), 'f')
    if s.startswith('-') and float(s) == 0:
        s = s[1:]
    return s
