"""Two independent time windows of the annotated IR clip, side by side."""
import csv
import json
import math
import subprocess
from collections import defaultdict

from pair import iou, probe


def make_pair(source, labels, output, count=300, offset=40):
    frames, fps, width, height = probe(source)
    gt = json.loads(labels.read_text())
    if count+offset > frames or len(gt['gt_rect']) != frames or len(gt['exist']) != frames:
        raise ValueError('Source and annotation lengths do not match')
    graph = ('[0:v]split=2[l][r];[l]trim=end_frame=%d,setpts=PTS-STARTPTS[a];'
             '[r]trim=start_frame=%d:end_frame=%d,setpts=PTS-STARTPTS[b];'
             '[a][b]hstack=inputs=2:shortest=1[out]' % (count, offset, offset+count))
    subprocess.run(['ffmpeg', '-nostdin', '-n', '-v', 'error', '-i', str(source),
                    '-filter_complex', graph, '-map', '[out]', '-an', '-c:v', 'libx264',
                    '-threads', '3', '-preset', 'veryfast', '-crf', '15', '-bf', '0',
                    '-pix_fmt', 'yuv420p', str(output)], check=True)
    if probe(output) != [count, fps, width*2, height]:
        raise ValueError('Invalid paired clip')
    return pair_truth(gt,width,count,offset)


def pair_truth(gt,width,count=300,offset=40):
    if len(gt['gt_rect']) < count+offset or len(gt['exist']) != len(gt['gt_rect']):
        raise ValueError('Incomplete IR labels for the paired clip')
    truth = []
    for frame in range(count):
        targets = {}
        for side, index in enumerate((frame, frame+offset)):
            if gt['exist'][index]:
                x, y, w, h = gt['gt_rect'][index]
                targets[side] = (x+width*side, y, w, h)
        truth.append(targets)
    return truth


def score_two(truth, table):
    predicted = defaultdict(dict)
    with table.open() as file:
        for row in csv.DictReader(file):
            frame, track = int(row['frame']), int(row['track'])
            rect = tuple(float(row[k]) for k in ('x','y','width','height'))
            if (not 0 <= frame < len(truth) or track < 1 or track in predicted[frame]
                    or not all(map(math.isfinite, rect)) or min(rect[2:]) <= 0):
                raise ValueError('Invalid or duplicate frame/track in multi-target CSV')
            predicted[frame][track] = rect
    both = hits = switches = total = tp = num = streak = longest = 0
    last = {}
    for frame, targets in enumerate(truth):
        boxes = predicted[frame]
        num += len(boxes)
        total += len(targets)
        # GT boxes are in disjoint halves, with an IoU threshold of 0.5.
        candidates = sorted(((iou(gt, box), side, tid) for side, gt in targets.items()
                             for tid, box in boxes.items()), reverse=True)
        matched = {}
        for overlap, side, tid in candidates:
            if overlap < .5:
                break
            if side not in matched and tid not in matched.values():
                matched[side] = tid
                switches += int(side in last and last[side] != tid)
                last[side] = tid
        tp += len(matched)
        both += len(targets) == 2
        hits += len(matched) == 2
        streak = streak+1 if len(matched)==2 else 0
        longest = max(longest, streak)
    if not both:
        raise ValueError('No two-target ground truth')
    return dict(synthetic=True, gt=total, tp=tp, fp=num-tp, fn=total-tp,
                both_gt_frames=both, both_matched=hits, both_recall=hits/both,
                longest_both=longest, id_changes=switches, f1=2*tp/max(1,total+num))
