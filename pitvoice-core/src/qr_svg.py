"""
Pure-Python ISO/IEC 18004 QR Code SVG Generator (Byte Mode, Error Correction Level M).
Zero external / C / PIL dependencies for clean PyInstaller packaging.
"""

from typing import List, Optional, Tuple


# GF(256) exp/log tables using primitive polynomial 0x11D
_GF_EXP: List[int] = [1] * 512
_GF_LOG: List[int] = [0] * 256
_x = 1
for _i in range(255):
    _GF_EXP[_i] = _x
    _GF_LOG[_x] = _i
    _x <<= 1
    if _x & 0x100:
        _x ^= 0x11D
for _i in range(255, 512):
    _GF_EXP[_i] = _GF_EXP[_i - 255]


def _gf_mul(a: int, b: int) -> int:
    if a == 0 or b == 0:
        return 0
    return _GF_EXP[_GF_LOG[a] + _GF_LOG[b]]


def _rs_generator(ec_len: int) -> List[int]:
    poly = [1]
    for i in range(ec_len):
        root = _GF_EXP[i]
        nxt = [0] * (len(poly) + 1)
        for j, coef in enumerate(poly):
            nxt[j] ^= coef
            nxt[j + 1] ^= _gf_mul(coef, root)
        poly = nxt
    return poly


def _rs_remainder(data: List[int], ec_len: int) -> List[int]:
    gen = _rs_generator(ec_len)
    buf = list(data) + [0] * ec_len
    for i in range(len(data)):
        coef = buf[i]
        if coef != 0:
            for j in range(1, len(gen)):
                buf[i + j] ^= _gf_mul(gen[j], coef)
    return buf[len(data):]


# (version, total_data_cw, num_blocks, block_data_cw, block_ec_cw, align_centers, rem_bits)
# All specified for Error Correction Level M (Versions 1..6 support up to 106 UTF-8 bytes)
_VERSION_SPECS: List[Tuple[int, int, int, int, int, Tuple[int, ...], int]] = [
    (1, 16, 1, 16, 10, (), 0),
    (2, 28, 1, 28, 16, (6, 18), 7),
    (3, 44, 1, 44, 26, (6, 22), 7),
    (4, 64, 2, 32, 18, (6, 26), 7),
    (5, 86, 2, 43, 24, (6, 30), 7),
    (6, 108, 4, 27, 16, (6, 34), 7),
]


def _format_bits(mask: int) -> int:
    """Computes 15-bit format info for EC level M (0b00) and mask 0..7."""
    data = (0b00 << 3) | (mask & 0x7)
    rem = data << 10
    poly = 0b10100110111
    for shift in range(4, -1, -1):
        if rem & (1 << (shift + 10)):
            rem ^= poly << shift
    return ((data << 10) | rem) ^ 0b101010000010010


def _encode_data_bits(payload: bytes) -> Tuple[int, List[int]]:
    n = len(payload)
    spec = None
    for s in _VERSION_SPECS:
        # 4-bit mode + 8-bit count = 12 bits + 4-bit terminator = 2 bytes max overhead
        if (2 + n) <= s[1]:
            spec = s
            break
    if spec is None:
        raise ValueError(f"Payload too long ({n} bytes; max 106)")

    version, total_data_cw, num_blocks, block_data_cw, block_ec_cw, _align, rem_bits = spec

    bits: List[int] = []

    def push_bits(val: int, width: int) -> None:
        for shift in range(width - 1, -1, -1):
            bits.append((val >> shift) & 1)

    push_bits(0b0100, 4)  # Byte mode
    push_bits(n, 8)
    for b in payload:
        push_bits(b, 8)

    cap_bits = total_data_cw * 8
    term_len = min(4, cap_bits - len(bits))
    push_bits(0, term_len)
    while len(bits) % 8 != 0:
        bits.append(0)

    data_cws: List[int] = []
    for i in range(0, len(bits), 8):
        byte_val = 0
        for j in range(8):
            byte_val = (byte_val << 1) | bits[i + j]
        data_cws.append(byte_val)

    pad_bytes = (0xEC, 0x11)
    pad_idx = 0
    while len(data_cws) < total_data_cw:
        data_cws.append(pad_bytes[pad_idx % 2])
        pad_idx += 1

    # Split into blocks and compute Reed-Solomon EC codewords
    blocks_data: List[List[int]] = []
    blocks_ec: List[List[int]] = []
    offset = 0
    for _ in range(num_blocks):
        blk = data_cws[offset : offset + block_data_cw]
        offset += block_data_cw
        blocks_data.append(blk)
        blocks_ec.append(_rs_remainder(blk, block_ec_cw))

    # Interleave codewords
    stream: List[int] = []
    for i in range(block_data_cw):
        for blk in blocks_data:
            stream.append(blk[i])
    for i in range(block_ec_cw):
        for ec in blocks_ec:
            stream.append(ec[i])

    out_bits: List[int] = []
    for cw in stream:
        for shift in range(7, -1, -1):
            out_bits.append((cw >> shift) & 1)
    out_bits.extend([0] * rem_bits)
    return version, out_bits


def _build_matrix(version: int, data_bits: List[int]) -> List[List[int]]:
    size = 17 + 4 * version
    # None = unassigned data module; 0 = light; 1 = dark
    grid: List[List[Optional[int]]] = [[None] * size for _ in range(size)]
    reserved: List[List[bool]] = [[False] * size for _ in range(size)]

    def set_fn(r: int, c: int, val: int) -> None:
        if 0 <= r < size and 0 <= c < size:
            grid[r][c] = val
            reserved[r][c] = True

    def place_finder(top: int, left: int) -> None:
        for dr in range(-1, 8):
            for dc in range(-1, 8):
                r, c = top + dr, left + dc
                if not (0 <= r < size and 0 <= c < size):
                    continue
                if dr in (-1, 7) or dc in (-1, 7):
                    set_fn(r, c, 0)
                elif dr in (0, 6) or dc in (0, 6) or (2 <= dr <= 4 and 2 <= dc <= 4):
                    set_fn(r, c, 1)
                else:
                    set_fn(r, c, 0)

    place_finder(0, 0)
    place_finder(0, size - 7)
    place_finder(size - 7, 0)

    # Alignment patterns
    centers = _VERSION_SPECS[version - 1][5]
    if centers:
        for r_c in centers:
            for c_c in centers:
                if (r_c <= 8 and c_c <= 8) or (r_c <= 8 and c_c >= size - 9) or (r_c >= size - 9 and c_c <= 8):
                    continue
                for dr in range(-2, 3):
                    for dc in range(-2, 3):
                        val = 1 if (abs(dr) == 2 or abs(dc) == 2 or (dr == 0 and dc == 0)) else 0
                        set_fn(r_c + dr, c_c + dc, val)

    # Timing patterns
    for i in range(8, size - 8):
        val = 1 if (i % 2 == 0) else 0
        if not reserved[6][i]:
            set_fn(6, i, val)
        if not reserved[i][6]:
            set_fn(i, 6, val)

    # Dark module & format reservation
    set_fn(4 * version + 9, 8, 1)
    for i in range(9):
        if not reserved[8][i]:
            set_fn(8, i, 0)
        if not reserved[i][8]:
            set_fn(i, 8, 0)
    for i in range(8):
        if not reserved[8][size - 1 - i]:
            set_fn(8, size - 1 - i, 0)
        if not reserved[size - 1 - i][8]:
            set_fn(size - 1 - i, 8, 0)

    # Place data bits in zig-zag columns skipping column 6
    bit_idx = 0
    up = True
    col = size - 1
    while col > 0:
        if col == 6:
            col -= 1
        rows = range(size - 1, -1, -1) if up else range(size)
        for r in rows:
            for dc in (0, -1):
                c = col + dc
                if not reserved[r][c]:
                    b = data_bits[bit_idx] if bit_idx < len(data_bits) else 0
                    grid[r][c] = b
                    bit_idx += 1
        up = not up
        col -= 2

    # Choose optimal mask 0..7
    def mask_cond(m: int, r: int, c: int) -> bool:
        if m == 0:
            return (r + c) % 2 == 0
        if m == 1:
            return r % 2 == 0
        if m == 2:
            return c % 3 == 0
        if m == 3:
            return (r + c) % 3 == 0
        if m == 4:
            return ((r // 2) + (c // 3)) % 2 == 0
        if m == 5:
            return ((r * c) % 2 + (r * c) % 3) == 0
        if m == 6:
            return (((r * c) % 2 + (r * c) % 3) % 2) == 0
        return (((r + c) % 2 + (r * c) % 3) % 2) == 0

    best_mat: Optional[List[List[int]]] = None
    best_penalty = float("inf")

    for mask in range(8):
        mat: List[List[int]] = [
            [
                (grid[r][c] if reserved[r][c] else (grid[r][c] ^ (1 if mask_cond(mask, r, c) else 0)))  # type: ignore[operator]
                for c in range(size)
            ]
            for r in range(size)
        ]

        # Apply format bits
        fmt = _format_bits(mask)
        for i in range(6):
            bit = (fmt >> i) & 1
            mat[i][8] = bit
            mat[8][size - 1 - i] = bit
        mat[7][8] = (fmt >> 6) & 1
        mat[8][size - 7] = (fmt >> 6) & 1
        mat[8][8] = (fmt >> 7) & 1
        mat[8][size - 8] = (fmt >> 7) & 1
        mat[8][7] = (fmt >> 8) & 1
        mat[size - 7][8] = (fmt >> 8) & 1
        for i in range(9, 15):
            bit = (fmt >> i) & 1
            mat[8][14 - i] = bit
            mat[size - 15 + i][8] = bit

        # Penalty score rules 1 & 3 (fast, avoids finder false-positives)
        penalty = 0
        for r in range(size):
            run = 1
            for c in range(1, size):
                if mat[r][c] == mat[r][c - 1]:
                    run += 1
                    if run == 5:
                        penalty += 3
                    elif run > 5:
                        penalty += 1
                else:
                    run = 1
        for c in range(size):
            run = 1
            for r in range(1, size):
                if mat[r][c] == mat[r - 1][c]:
                    run += 1
                    if run == 5:
                        penalty += 3
                    elif run > 5:
                        penalty += 1
                else:
                    run = 1
        for r in range(size - 1):
            for c in range(size - 1):
                v = mat[r][c]
                if v == mat[r][c + 1] == mat[r + 1][c] == mat[r + 1][c + 1]:
                    penalty += 3

        if penalty < best_penalty:
            best_penalty = penalty
            best_mat = mat

    assert best_mat is not None
    return best_mat


def generate_qr_matrix(text: str) -> List[List[int]]:
    """Encodes UTF-8 `text` as a QR matrix (1=dark, 0=light)."""
    version, data_bits = _encode_data_bits(text.encode("utf-8"))
    return _build_matrix(version, data_bits)


def generate_qr_svg(text: str, size_px: int = 116, quiet_zone: int = 4) -> str:
    """
    Returns a crisp inline SVG `<svg ...>` representing `text` as a scannable QR code
    on a solid white `#FFFFFF` background.
    """
    mat = generate_qr_matrix(text)
    n = len(mat)
    dim = n + quiet_zone * 2
    cmds: List[str] = []
    for r in range(n):
        row = mat[r]
        c = 0
        while c < n:
            if row[c]:
                start = c
                while c < n and row[c]:
                    c += 1
                span = c - start
                cmds.append(f"M{start + quiet_zone},{r + quiet_zone}h{span}v1h-{span}z")
            else:
                c += 1
    path_d = "".join(cmds)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {dim} {dim}" '
        f'width="{int(size_px)}" height="{int(size_px)}" shape-rendering="crispEdges">'
        f'<rect width="100%" height="100%" fill="#FFFFFF"/>'
        f'<path d="{path_d}" fill="#000000"/>'
        f"</svg>"
    )
