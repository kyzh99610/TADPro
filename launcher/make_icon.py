"""Draw the TADPro icon and write tadpole.ico (all Windows sizes) and tadpole.png (256 px).

A pale stage 48 Xenopus laevis tadpole in a glass dish: dark, with the lit 25% ROI in the
upper left. Its eyes are in the ROI and its tail curls into the dark. 16-32 px use a simpler drawing (no gut coil
or melanophores, bigger eyes) so the tadpole still reads. `--style pose` also marks the five tracked points (left
eye, right eye, gut, tail mid, tail end); tried and not used, because the points cover the eyes.

Run: uv run --project ..\\tadpole_behavior python make_icon.py [out.ico] [--style plain|pose]
"""

import io
import struct
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Arc, Circle, Ellipse, Polygon, Wedge  # noqa: E402
from PIL import Image, ImageChops, ImageFilter  # noqa: E402
from scipy.interpolate import splev, splprep  # noqa: E402

# Xenopus laevis tadpole colors (stage 48/49 seen from above): pale, see-through, a little yellow
SKIN, SKIN_EDGE = "#F6EBC4", "#9C7F3E"
FIN, FIN_EDGE = "#FBF4DC", "#CDB474"
GUT, EYE, IRIS, SPECK = "#9A8240", "#1E1C18", "#C9A23C", "#6B5A35"
# dish: the app's navy for the dark part, warm white for the lit ROI, a glass rim
DARK_IN, DARK_OUT = "#24476E", "#0B1626"
LIGHT_IN, LIGHT_OUT = "#FFFEF8", "#EAE3CC"
RIM, RIM_EDGE = "#DCE7EC", "#2C4253"
POSE = "#2F9BFF"  # the tracked points and skeleton

C = np.array([0.5, 0.5])  # the canvas is 1 x 1 data units, y up
STYLES = ("plain", "pose")


def pt(width: float) -> float:
    """Line width in points for a width in canvas units (the figure is 1 inch = 72 pt across)."""
    return width * 72


def rgb(h: str) -> np.ndarray:
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255


def radial(ax, inner: str, outer: str, center, radius: float, clip, z: float) -> None:
    """A radial gradient image (inner color at center, outer at radius), clipped to a patch."""
    n = 400
    yy, xx = np.mgrid[1:0:n * 1j, 0:1:n * 1j]
    t = np.clip(np.hypot(xx - center[0], yy - center[1]) / radius, 0, 1)[..., None] ** 1.3
    im = ax.imshow((1 - t) * rgb(inner) + t * rgb(outer), extent=(0, 1, 0, 1), zorder=z, interpolation="bilinear")
    im.set_clip_path(clip)


def smooth_closed(pts, n=200):
    pts = np.asarray(pts, float)
    tck, _ = splprep([np.r_[pts[:, 0], pts[0, 0]], np.r_[pts[:, 1], pts[0, 1]]], s=0, per=True)
    return np.column_stack(splev(np.linspace(0, 1, n), tck))


def tadpole(ax, x, y, ang_deg, s, detail=True, pose=False, z=10.0):
    """Pale X. laevis tadpole seen from above, head along ang_deg; (x, y) = eye midpoint; s = size (canvas units).
    The tail curls (swimming); line widths scale with s."""
    a = np.deg2rad(ang_deg)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])

    def T(p):
        return np.atleast_2d(p) * s @ R.T + [x, y]

    # tail: a tapering see-through fin along a curved midline, the notochord down the middle
    t = np.linspace(0, 1, 120)
    mid = np.c_[-0.55 - 2.45 * t, 0.62 * np.sin(np.pi * 1.15 * t) * t ** 0.9]
    d = np.gradient(mid, axis=0)
    nrm = np.c_[-d[:, 1], d[:, 0]] / np.hypot(d[:, 0], d[:, 1])[:, None]
    half = ((0.17 if detail else 0.22) * (1 - t) ** 0.65 + 0.012)[:, None]
    fin = np.r_[mid + nrm * half, (mid - nrm * half)[::-1]]
    ax.add_patch(Polygon(T(fin), closed=True, fc=FIN, ec=FIN_EDGE, lw=pt(0.035 * s), alpha=0.8 if detail else 0.97,
                         zorder=z))
    ax.plot(*T(mid).T, color="#C4AA66", lw=pt(0.04 * s), alpha=0.9, zorder=z + 0.1, solid_capstyle="round")
    # body: broad flat head (eyes on its outer edge), narrowing to the trunk
    half_outline = [(0.46, 0.0), (0.42, 0.2), (0.3, 0.38), (0.12, 0.47), (-0.12, 0.45), (-0.42, 0.37),
                    (-0.68, 0.22), (-0.86, 0.08)]
    outline = smooth_closed(half_outline + [(-0.9, 0.0)] + [(x_, -y_) for x_, y_ in half_outline[::-1][:-1]])
    ax.add_patch(Polygon(T(outline), closed=True, fc=SKIN, ec=SKIN_EDGE, lw=pt((0.045 if detail else 0.075) * s),
                         zorder=z + 0.2))
    gc = np.array([-0.42, 0.0])
    if detail:
        # gut coil seen through the belly
        ax.add_patch(Ellipse(tuple(T(gc)[0]), 0.62 * s, 0.5 * s, angle=ang_deg, fc="#E6D59A", ec="none",
                             alpha=0.9, zorder=z + 0.3))
        th = np.linspace(0, 5.0 * np.pi, 180)
        rr = 0.03 + 0.03 * th / np.pi
        coil = np.c_[gc[0] + rr * np.cos(th) * 1.15, gc[1] + rr * np.sin(th) * 0.95]
        ax.plot(*T(coil).T, color=GUT, lw=pt(0.035 * s), alpha=0.95, zorder=z + 0.4)
        # melanophores: a cluster in the dorsal skin over the brain, between and just behind the eyes
        rng = np.random.default_rng(7)
        ang_ = rng.uniform(0, 2 * np.pi, 14)
        rad_ = np.sqrt(rng.uniform(0, 1, 14))
        sp = np.c_[0.1 + 0.17 * rad_ * np.cos(ang_), 0.095 * rad_ * np.sin(ang_)]
        sz = rng.uniform(1.4, 3.2, 14)
        for (px, py), szi in zip(sp, sz):  # small branched (dendritic) cells
            for _ in range(4):
                a_ = rng.uniform(0, 2 * np.pi)
                L = 0.035 * szi / 2.3
                ax.plot(*T([[px, py], [px + L * np.cos(a_), py + L * np.sin(a_)]]).T, color=SPECK,
                        lw=pt(0.012 * s), alpha=0.7, zorder=z + 0.35, solid_capstyle="round")
            ax.add_patch(Circle(T([px, py])[0], 0.008 * szi * s, fc=SPECK, ec="none", alpha=0.85, zorder=z + 0.36))
    # eyes on the outer edges of the head: dark, with a gold iris (bigger in the small drawing so they show)
    k = 1.0 if detail else 1.4
    eyes = np.array([[0.14, 0.43], [0.14, -0.43]])
    for e in T(eyes):
        ax.add_patch(Circle(e, 0.105 * k * s, fc=IRIS, ec="#7A6228", lw=pt(0.015 * s), zorder=z + 0.5))
        ax.add_patch(Circle(e, 0.07 * k * s, fc=EYE, ec="none", zorder=z + 0.6))
    if pose:
        # the five tracked points and the skeleton: eyes -> gut -> tail mid -> tail end
        nodes = np.r_[eyes, [gc], mid[[55, -1]]]
        for i, j in ((0, 2), (1, 2), (2, 3), (3, 4)):
            ax.plot(*T(nodes[[i, j]]).T, color=POSE, lw=pt(0.032 * s), alpha=0.75, zorder=z + 0.7,
                    solid_capstyle="round")
        for p in T(nodes):
            ax.add_patch(Circle(p, 0.058 * s, fc=POSE, ec="white", lw=pt(0.022 * s), zorder=z + 0.8))
    return T(mid)


def _figure(big):
    fig = plt.figure(figsize=(1, 1), dpi=big)
    fig.patch.set_alpha(0)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 1), ax.set_ylim(0, 1), ax.set_aspect("equal"), ax.axis("off")
    return fig, ax


def _image(fig, big) -> Image.Image:
    buf = io.BytesIO()
    fig.savefig(buf, dpi=big, transparent=True)
    plt.close(fig)
    return Image.open(io.BytesIO(buf.getvalue())).convert("RGBA")


def render(px: int, style: str = "plain") -> Image.Image:
    """The icon at px x px: drawn at 8x (dish layer, tadpole layer with a soft shadow) and scaled down."""
    detail = px >= 40
    big = max(px * 8, 768)
    r_out = 0.485
    rim_w = 0.045 if detail else 0.06
    r_in = r_out - rim_w
    # head pointing up-left with the eyes in the lit ROI. Small sizes: the head at the ROI's corner and the body in
    # the dark, or the pale head and the lit ROI merge into one blob
    s = 0.205 if detail else 0.175
    eye_mid = C + (0.235 if detail else 0.075) * np.array([-1, 1]) / np.sqrt(2)

    # layer 1: the dish
    fig, ax = _figure(big)
    ax.add_patch(Circle(C, r_out, fc=RIM, ec=RIM_EDGE, lw=pt(0.014 if detail else 0.03), zorder=1))
    floor = Circle(C, r_in, fc="none", ec="none", zorder=2)
    ax.add_patch(floor)
    radial(ax, DARK_IN, DARK_OUT, C, r_in, floor, z=2)
    roi = Wedge(C, r_in, 90, 180, fc="none", ec="none", zorder=3)
    ax.add_patch(roi)
    radial(ax, LIGHT_IN, LIGHT_OUT, C + [-0.1, 0.1], r_in * 1.05, roi, z=3)
    ax.add_patch(Circle(C, r_in, fc="none", ec=RIM_EDGE, lw=pt(0.008 if detail else 0.02), zorder=4))
    if detail:
        ax.add_patch(Arc(C, 2 * (r_out - rim_w / 2), 2 * (r_out - rim_w / 2), theta1=100, theta2=170,
                         color="white", lw=pt(rim_w * 0.4), alpha=0.85, zorder=5))
    dish = _image(fig, big)

    # layer 2: the tadpole
    fig, ax = _figure(big)
    tadpole(ax, *eye_mid, 135, s=s, detail=detail, pose=detail and style == "pose")
    tad = _image(fig, big)

    # a soft shadow under the tadpole, inside the dish
    a = tad.getchannel("A").filter(ImageFilter.GaussianBlur(big * 0.008))
    a = ImageChops.offset(a, int(big * 0.008), int(big * 0.014)).point(lambda v: int(v * 0.5))
    shadow = Image.new("RGBA", tad.size, (5, 10, 20, 0))
    shadow.putalpha(ImageChops.multiply(a, dish.getchannel("A")))
    out = Image.alpha_composite(Image.alpha_composite(dish, shadow), tad)
    return out.resize((px, px), Image.LANCZOS)


SIZES = (256, 128, 96, 64, 48, 40, 32, 24, 20, 16)


def write_ico(path: Path, style: str = "plain") -> None:
    pngs = []
    for size in SIZES:
        b = io.BytesIO()
        render(size, style).save(b, "PNG")
        pngs.append(b.getvalue())
    header = struct.pack("<HHH", 0, 1, len(SIZES))
    offset = 6 + 16 * len(SIZES)
    entries, data = b"", b""
    for size, png in zip(SIZES, pngs):
        entries += struct.pack("<BBBBHHII", size % 256, size % 256, 0, 0, 1, 32, len(png), offset + len(data))
        data += png
    path.write_bytes(header + entries + data)


if __name__ == "__main__":
    args = sys.argv[1:]
    style = "plain"
    if "--style" in args:
        i = args.index("--style")
        style = args[i + 1]
        del args[i:i + 2]
    if style not in STYLES:
        sys.exit(f"--style must be one of {', '.join(STYLES)}")
    out = Path(args[0]) if args else Path(__file__).with_name("tadpole.ico")
    write_ico(out, style)
    render(256, style).save(out.with_suffix(".png"))
    print(f"wrote {out}")
