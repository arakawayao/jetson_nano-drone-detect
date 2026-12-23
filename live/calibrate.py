"""Click corresponding stationary features on a synchronized frame pair."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from fusion import validate


def estimate(points):
    p = np.array(points,np.float64).reshape(-1,2,2)
    if len(p)<6:
        raise ValueError('Select at least 6 pairs')
    rgb,ir = p[:,0],p[:,1]
    h,mask = cv2.findHomography(ir,rgb,cv2.RANSAC,.012)
    if h is None or int(mask.sum())<max(6,.75*len(p)):
        raise ValueError('Not enough consistent points')
    ok = mask.ravel().astype(bool)
    for plane in (ir,rgb):
        hull = cv2.convexHull(plane[ok].astype(np.float32))
        if cv2.contourArea(hull)<.06:
            raise ValueError('Spread points over the field of view')
    delta = cv2.perspectiveTransform(ir[None],h)[0]-rgb
    error = np.linalg.norm(delta[ok],axis=1)
    return dict(ir_to_rgb=validate(h.ravel().tolist()),tolerance=min(.025,max(.004,2*float(np.median(error)))),
                inliers=int(ok.sum()),pairs=len(p),median_fit_error=float(np.median(error)))


def image(name):
    img = cv2.imdecode(np.fromfile(name,dtype=np.uint8),cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError('Expected a still image')
    return cv2.resize(img,(620,430))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('rgb')
    p.add_argument('ir')
    p.add_argument('output',type=Path)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    frame = np.hstack([image(args.rgb),image(args.ir)])
    points = []
    title = 'RGB / IR registration'
    cv2.namedWindow(title)

    def click(event,x,y,flags,param):
        if event==cv2.EVENT_LBUTTONDOWN and x//620==len(points)%2 and 0<=y<430:
            points.append(((x%620)/620,y/430))
        elif event==cv2.EVENT_RBUTTONDOWN and points:
            points.pop()
    cv2.setMouseCallback(title,click)
    try:
        while cv2.getWindowProperty(title,cv2.WND_PROP_VISIBLE)>=1:
            view = cv2.copyMakeBorder(frame,0,44,0,0,cv2.BORDER_CONSTANT,value=(27,25,22))
            for k,(x,y) in enumerate(points):
                anchor = (round(620*x)+620*(k%2),round(430*y))
                cv2.drawMarker(view,anchor,(35,200,255),cv2.MARKER_CROSS,14,2)
                cv2.putText(view,str(1+k//2),(anchor[0]+7,anchor[1]),0,.5,(25,245,245),2)
            status = 'RGB' if len(points)%2==0 else 'IR'
            cv2.putText(view,'%d pairs    |    %s'%(len(points)//2,status),(18,459),0,.65,(160,240,180),1,cv2.LINE_AA)
            cv2.imshow(title,view)
            key = cv2.waitKey(25)&255
            if key==27:
                break
            if key in (10,13) and len(points)%2==0:
                try:
                    cfg = estimate(points)
                except ValueError as e:
                    print(e)
                    continue
                with args.output.open('x') as f:
                    json.dump(cfg,f,indent=2)
                print('Saved',args.output,cfg)
                break
    finally:
        cv2.destroyAllWindows()


if __name__=='__main__':
    main()
