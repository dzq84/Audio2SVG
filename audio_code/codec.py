"""The Audio Code v1 format and its geometric Mel encoder and decoder."""
from collections import Counter
from io import BytesIO
import re

import cairosvg
import contourpy
from defusedxml import ElementTree
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

NS = "http://www.w3.org/2000/svg"
FORMAT = "audio-code-mel-v1"
BANDS, SAMPLE_RATE, HOP, MAX_FRAMES = 80, 22050, 256, 2048
DB = 20 / np.log(10)
VIEW = 1024
LEVELS = np.arange(-100, 1, 10, dtype=np.float32)
BOUNDS = np.r_[LEVELS[0] - 5, (LEVELS[:-1] + LEVELS[1:]) / 2, LEVELS[-1] + 5]
PALETTE = ("#ffffff", "#4666dd", "#3aa3fc", "#18d7ca", "#43f787", "#9cfe40",
           "#d7e535", "#fbb637", "#f9751d", "#da3907", "#a11201")
COLORS = np.array([list(bytes.fromhex(color[1:])) for color in PALETTE], dtype=np.uint8)


def polygon_area(points):
    x,y=points.T
    return float(0.5 * abs(np.dot(x,np.roll(y,-1)) - np.dot(y,np.roll(x,-1))))


def simplify_line(points, tolerance):
    if len(points)<=2:
        return points
    vector=points[-1]-points[0]
    length=np.linalg.norm(vector)
    relative=points-points[0]
    distance=np.abs(vector[0]*relative[:,1]-vector[1]*relative[:,0])/length if length>0 else np.linalg.norm(relative,axis=1)
    index=int(distance.argmax())
    if distance[index]<=tolerance:
        return points[[0,-1]]
    left=simplify_line(points[:index+1],tolerance)
    right=simplify_line(points[index:],tolerance)
    return np.concatenate((left[:-1],right))


def simplify_ring(points, tolerance):
    points=points[:-1] if np.array_equal(points[0],points[-1]) else points
    if len(points)<=3:
        return points
    split=int(np.linalg.norm(points-points[0],axis=1).argmax())
    one=simplify_line(points[:split+1],tolerance)
    two=simplify_line(np.concatenate((points[split:],[points[0]])),tolerance)
    return np.concatenate((one[:-1],two[:-1]))


def geometry(point,shape):
    return (round(VIEW*point[0]/shape[1]), round(VIEW*(1-point[1]/shape[0])))


def coord(point,shape):
    return "%d %d"%geometry(point,shape)


def segment(points,tolerance,shape):
    start,end=points[[0,-1]]
    if len(points)<3:
        return "L"+coord(end,shape),Counter(L=1)
    length=np.linalg.norm(np.diff(points,axis=0),axis=1)
    total=float(length.sum())
    if total==0:
        return "L"+coord(end,shape),Counter(L=1)
    t=np.r_[0,np.cumsum(length)]/total
    t[-1]=1.0
    u=t[:,None]
    line=(1-u)*start+u*end
    err=np.linalg.norm(points-line,axis=1)
    if err.max()<=tolerance:
        return "L"+coord(end,shape),Counter(L=1)
    if len(points)>=4:
        weights=2*u*(1-u)
        residual=points-(1-u)**2*start-u**2*end
        control=(weights*residual).sum(axis=0)/np.square(weights).sum()
        mid=(u[1:]+u[:-1])/2
        quad=np.concatenate((u,mid))
        fitted=(1-quad)**2*start+2*quad*(1-quad)*control+quad**2*end
        ground=np.concatenate((points,(points[1:]+points[:-1])/2))
        error=np.linalg.norm(fitted-ground,axis=1).max()
        if error<=tolerance:
            return "Q"+coord(control,shape)+" "+coord(end,shape),Counter(Q=1)
    index=int(np.clip(err.argmax(),1,len(points)-2))
    left,nleft=segment(points[:index+1],tolerance,shape)
    right,nright=segment(points[index:],tolerance,shape)
    return left+right,nleft+nright


def convert_ring(ring,tolerance,shape,method):
    points=ring[:-1] if np.array_equal(ring[0],ring[-1]) else ring
    if len(points)<3:
        return "",Counter()
    if method=="curves":
        opposite=np.linalg.norm(points-points[0],axis=1).argmax()
        one,stats1=segment(points[:opposite+1],tolerance,shape)
        two,stats2=segment(np.concatenate((points[opposite:],points[:1])),tolerance,shape)
        if len(one+two) < len(points)*11:
            edges=stats1+stats2
            if sum(edges.values())>=3 or edges.get("Q",0):
                return "M"+coord(points[0],shape)+one+two+"Z",edges
    if tolerance:
        points=simplify_ring(points,tolerance)
    if len(points)<3:
        return "",Counter()
    return "M"+" ".join(coord(p,shape) for p in points)+"Z",Counter(L=len(points))


def encode_mel(reference, tolerance=.36, min_area=.5):
    reference = np.asarray(reference, dtype=np.float32)
    if reference.ndim != 2 or reference.shape[0] != BANDS or not 1 <= reference.shape[1] <= MAX_FRAMES:
        raise ValueError(f"Expected a Mel array of shape ({BANDS}, 1–{MAX_FRAMES}).")
    if not np.isfinite(reference).all():
        raise ValueError("Mel values must be finite.")
    if not np.isfinite([tolerance, min_area]).all() or min(tolerance, min_area) < 0:
        raise ValueError("Geometry thresholds must be finite and nonnegative.")
    method = "curves"
    shape=reference.shape
    bands,frames=shape
    field=np.clip(gaussian_filter(reference*DB,sigma=.6,mode="nearest"),LEVELS[0],LEVELS[-1])
    x=np.r_[0,np.arange(frames)+.5,frames]
    y=np.r_[0,np.arange(bands)+.5,bands]
    contours=contourpy.contour_generator(x,y,np.pad(field,1,mode="edge"),fill_type="OuterOffset")
    output=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{VIEW}" height="{VIEW}" viewBox="0 0 {VIEW} {VIEW}" preserveAspectRatio="none" data-format="{FORMAT}" data-frames="{frames}">',
            f'  <rect width="{VIEW}" height="{VIEW}" fill="#ffffff"/>']
    counts=Counter()
    for level in range(1,len(LEVELS)):
        lower=BOUNDS[level]
        upper=BOUNDS[-1]
        components,offsets=contours.filled(lower,upper)
        shade="#"+bytes(COLORS[level]).hex()
        paths=[]
        for vertices,ranges in zip(components,offsets):
            ring_data=[]
            for index,(begin,end) in enumerate(zip(ranges[:-1],ranges[1:])):
                ring=vertices[begin:end]
                if min_area and polygon_area(ring)<min_area:
                    if index==0:
                        break
                    continue
                path,segments=convert_ring(ring,tolerance,shape,method)
                if not path:
                    if index==0:
                        break
                    continue
                ring_data.append(path)
                counts.update(segments)
            if ring_data:
                paths.append("".join(ring_data))
                counts["regions"]+=1
                counts["holes"]+=len(ring_data)-1
        if not paths:
            continue
        output.append(f'  <g fill="{shade}" fill-rule="evenodd" id="level-{int(-LEVELS[level])}-db">')
        output.extend('    <path d="'+p+'"/>' for p in paths)
        output.append("  </g>")
    output.append("</svg>")
    return "\n".join(output)+"\n",counts



_ATTRIBUTES = {
    "svg": {"width", "height", "viewBox", "data-format", "data-frames", "preserveAspectRatio"},
    "g": {"id", "fill", "fill-rule", "display", "transform", "opacity"},
    "path": {"id", "fill", "d", "fill-rule", "display", "transform", "opacity"},
    "rect": {"id", "x", "y", "width", "height", "fill", "display", "transform", "opacity"},
}


def svg_frames(svg):
    if len(svg) > 2_000_000:
        raise ValueError("Audio Code SVG exceeds the supported document size.")
    root = ElementTree.fromstring(svg)
    if root.tag != f"{{{NS}}}svg" or root.get("data-format") != FORMAT:
        raise ValueError(f"Expected a {FORMAT} SVG.")
    frames = int(root.get("data-frames", "0"))
    if not 1 <= frames <= MAX_FRAMES or root.get("viewBox") != f"0 0 {VIEW} {VIEW}":
        raise ValueError("Invalid Audio Code frame count or canvas.")
    for element in root.iter():
        kind = element.tag.rsplit("}", 1)[-1]
        allowed = _ATTRIBUTES.get(kind)
        if not element.tag.startswith(f"{{{NS}}}") or allowed is None or set(element.attrib) - allowed:
            raise ValueError("Audio Code v1 supports self-contained rect, g and path geometry.")
        if any(re.search(r"url\s*\(", value, flags=re.I) for value in element.attrib.values()):
            raise ValueError("External resources are unavailable in Audio Code SVG.")
    return frames


def decode_mel(svg):
    """Render the visible geometry and read its palette at Mel-cell centers."""
    if isinstance(svg, str):
        svg = svg.encode()
    frames = svg_frames(svg)
    factor = 4
    png = cairosvg.svg2png(bytestring=svg, output_width=frames * factor,
                           output_height=BANDS * factor, background_color="#ffffff")
    with Image.open(BytesIO(png)) as image:
        rgb = np.asarray(image.convert("RGB"))[factor // 2::factor, factor // 2::factor][::-1]
    differences = rgb[..., None, :].astype(np.float32) - COLORS
    nearest = np.square(differences).sum(axis=-1).argmin(axis=-1)
    return np.ascontiguousarray(LEVELS[nearest] / DB)


def statistics(target, prediction):
    distance = np.abs(target - prediction) * DB
    active = target >= np.max(target, axis=(-2, -1), keepdims=True) - 40 / DB
    return {"mae_db": float(distance.mean()), "active_mae_db": float(distance[active].mean())}
