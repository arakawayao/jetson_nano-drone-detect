"""Late fusion in normalized visible coordinates. No predicted-only outputs."""
import math
from dataclasses import dataclass


def validate(h):
    if len(h) != 9 or not all(math.isfinite(x) for x in h):
        raise ValueError('Expected nine finite IR-to-visible homography coefficients')
    a, b, c, d, e, f, g, k, z = h
    if abs(a*(e*z-f*k)-b*(d*z-f*g)+c*(d*k-e*g)) < 1e-8:
        raise ValueError('Singular registration')
    if min(z, g+z, k+z, g+k+z) < 1e-6:
        raise ValueError('Registration crosses the image plane')
    return list(h)


def project(box, h):
    x, y, w, height = box[:4]
    points = []
    for u in (x, x+w):
        for v in (y, y+height):
            s = h[6]*u+h[7]*v+h[8]
            points.append(((h[0]*u+h[1]*v+h[2])/s, (h[3]*u+h[4]*v+h[5])/s))
    xx, yy = zip(*points)
    return [min(xx), min(yy), max(xx)-min(xx), max(yy)-min(yy)]


def center(r):
    return r[0]+r[2]/2, r[1]+r[3]/2


def overlap(a,b):
    x = max(0.,min(a[0]+a[2],b[0]+b[2])-max(a[0],b[0]))
    y = max(0.,min(a[1]+a[3],b[1]+b[3])-max(a[1],b[1]))
    return x*y/max(1e-10,a[2]*a[3]+b[2]*b[3]-x*y)


def dedupe(candidates):
    keep = []
    for box in sorted(candidates,key=lambda t:t[4],reverse=True):
        if not any(overlap(box,b)>.49 and cost(box,b,.32)<1 for b in keep):
            keep.append(box)
    return keep


def outside_osd(candidates, regions):
    for box in candidates:
        x,y = center(box)
        if not any(l<=x<=r and t<=y<=b for l,t,r,b in regions):
            yield box


def cost(a, b, radius, tolerance=0.):
    ratio = (a[2]*a[3])/max(1e-10, b[2]*b[3])
    if not .28 < ratio < 3.6:
        return 2.
    x, y = center(a)
    u, v = center(b)
    d = math.hypot((x-u)/(max(a[2], b[2])+tolerance),
                   (y-v)/(max(a[3], b[3])+tolerance))
    return .8*d/radius+.16*abs(math.log(ratio)) if d <= radius else 2.


def assign(matrix, cols):
    """Minimum-cost one-to-one matching. An unmatched row costs 1."""
    n = len(matrix)
    m = cols+n
    u, v = [0.]*(n+1), [0.]*(m+1)
    row, prev = [0]*(m+1), [0]*(m+1)
    for i in range(1, n+1):
        row[0] = i
        j = 0
        slack, used = [math.inf]*(m+1), [False]*(m+1)
        while row[j]:
            used[j] = True
            r, delta = row[j], math.inf
            for k in range(1, m+1):
                if used[k]:
                    continue
                value = (matrix[r-1][k-1] if k <= cols else 1.)-u[r]-v[k]
                if value < slack[k]:
                    slack[k], prev[k] = value, j
                if slack[k] < delta:
                    delta, best = slack[k], k
            for k in range(m+1):
                if used[k]:
                    u[row[k]] += delta
                    v[k] -= delta
                else:
                    slack[k] -= delta
            j = best
        while j:
            k = prev[j]
            row[j] = row[k]
            j = k
    return {row[k]-1:k-1 for k in range(1, cols+1) if row[k]}


def observations(rgb, ir, h, tolerance):
    projected = [project(b, h) for b in ir]
    pairs = assign([[cost(a, b, .85, tolerance) for b in projected] for a in rgb], len(ir))
    for i, a in enumerate(rgb):
        if i not in pairs:
            yield a[:4], a[4], a, None
            continue
        j = pairs[i]
        b = ir[j]
        # Agreement bonus, not a calibrated probability. Keep native boxes for drawing.
        top, low = max(a[4], b[4]), min(a[4], b[4])
        score = top+.5*low*(1-top)
        weight = a[4]/max(1e-6, a[4]+b[4])
        rect = [weight*x+(1-weight)*y for x, y in zip(a[:4], projected[j])]
        yield rect, score, a, b
    for j, b in enumerate(ir):
        if j not in pairs.values():
            yield projected[j], b[4], None, b


@dataclass
class Track:
    uid: int
    last: int
    rect: list
    vx: float = 0.
    vy: float = 0.
    hits: int = 1
    confirmed: bool = False
    strong: int = 0

    def distance(self, rect, frame):
        gap = frame-self.last
        t = min(4, gap)
        x, y, w, h = self.rect
        predicted = [x+self.vx*t, y+self.vy*t, w, h]
        gate = min(1.7, .89+.075*gap)
        return min(cost(predicted, rect, gate), cost(self.rect, rect, gate)+.14)+min(.18, .012*(gap-1))

    def update(self, rect, frame):
        x, y = center(self.rect)
        u, v = center(rect)
        gap = frame-self.last
        self.vx = .55*self.vx+.45*(u-x)/gap if gap <= 3 else 0.
        self.vy = .55*self.vy+.45*(v-y)/gap if gap <= 3 else 0.
        self.rect, self.last = rect, frame
        self.hits += 1


class Fusion:
    def __init__(self, registration, fps):
        self.h = validate(registration['ir_to_rgb'])
        self.osd = registration.get('osd',{})
        for key,regions in self.osd.items():
            if key not in ('rgb','ir') or not all(0<=l<r<=1 and 0<=t<b<=1 for l,t,r,b in regions):
                raise ValueError('OSD regions must be normalized [left,top,right,bottom]')
        self.tolerance = float(registration.get('tolerance', .005))
        if not 0 <= self.tolerance <= .05 or not 1 <= fps <= 240:
            raise ValueError('Invalid tolerance or fps')
        self.keep = round(1.5*fps)
        self.tracks = []
        self.next_id = 1
        self.frame = -1

    def step(self, frame, rgb, ir):
        if frame <= self.frame:
            raise ValueError('Frame IDs must increase')
        self.frame = frame
        for group in (rgb, ir):
            if len(group) > 64 or any(len(b) != 5 or not all(math.isfinite(x) for x in b)
                    or min(b[2:4]) <= 0 or not 0 <= b[4] <= 1 for b in group):
                raise ValueError('Invalid detections')
        v = dedupe(outside_osd(rgb,self.osd.get('rgb',())))
        i = dedupe(outside_osd(ir,self.osd.get('ir',())))
        obs = list(observations(v,i,self.h,self.tolerance))
        self.tracks = [t for t in self.tracks if frame-t.last <= (self.keep if t.confirmed and t.hits >= 4 else 2)]
        matches = {}
        # Fresh tracks take precedence over long-lost tracks.
        for rank in (0,1,2):
            active = [t for t in self.tracks if (2 if not t.confirmed else int(frame-t.last>2))==rank]
            ix = [j for j in range(len(obs)) if j not in matches]
            matrix = [[t.distance(obs[j][0],frame)+.16*(1-obs[j][1]) for j in ix] for t in active]
            for i, k in assign(matrix, len(ix)).items():
                matches[ix[k]] = active[i]
        result = []
        for j in sorted(range(len(obs)),key=lambda j:(j not in matches,-obs[j][1])):
            rect,score,a,b = obs[j]
            track = matches.get(j)
            if track is None:
                # Require sustained evidence to open a unilateral track. Weak measurements
                # can continue an established ID but cannot create one by themselves.
                if score < (.25 if a and b else .5):
                    continue
                if any(overlap(rect,t['rect'])>.40 and cost(rect,t['rect'],.38)<1 for t in result):
                    continue
                track = Track(self.next_id, frame, rect)
                self.next_id += 1
                self.tracks.append(track)
            else:
                track.update(rect, frame)
            track.strong = track.strong+1 if score>=.5 else 0
            if (a and b) or score >= .7 or track.strong>=2:
                track.confirmed = True
            if track.confirmed:
                result.append(dict(id=track.uid, score=round(score, 5), rgb=a, ir=b,
                                   rect=rect, source='RGB+IR' if a and b else 'RGB' if a else 'IR'))
        return result
