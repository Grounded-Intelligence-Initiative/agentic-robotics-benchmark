#!/usr/bin/env python3
"""Software regressions; no physics rollouts. Run after copying public assets."""
import copy,math,unittest,base64,io
from unittest.mock import patch
import numpy as np
from PIL import Image
import controller as c

def pieces(colors):
    result=[];by=c.ROBOT["bases"]["left"]["position"][1]
    for i,color in enumerate(colors):
        p=copy.deepcopy(c.TEMPLATES[1]);angle=-.65+i*.26
        p.update(color=color,p=np.array([.4*math.cos(angle),by+.4*math.sin(angle),.77]),
                 item="left_item"+str(i))
        result.append(p)
    return result
def observation(step):
    s=dict(joints=[0.,1.5,1.,0.,0.,0.],finger_positions=[.01,.01],
           jaw_reference=0.,reference=[0.,1.5,1.,0.,0.,0.])
    return {"time":6.*step,"arms":{"left":copy.deepcopy(s),"right":copy.deepcopy(s)}}
def fake_plan(obs,index,piece):
    if piece["item"]=="left_item0": raise ValueError("synthetic unreachable target")
    actions=[]
    for phase in range(3):
        q=[.1*(phase+1),1.5,1.,0.,0.,0.]
        actions.append(dict(arm="left",item=piece["item"],
            waypoints=[[0.]+q+[0.],[1.]+q+[0.]]))
    return actions

class Regression(unittest.TestCase):
    # The seven v2 mocked checks are retained as scheduler/association unit tests.
    def test_color_counts_do_not_define_ids(self):
        variants=[["blue"]*6,
                  ["violet","yellow","violet","blue","yellow","violet"],
                  ["unsupported","yellow","blue","orange","blue","blue"]]
        for colors in variants:
            detections=pieces(colors)
            with patch.object(c,"blobs",return_value=list(reversed(detections))):
                found=c.assign_left({})
            self.assertEqual([x["item"] for x in found],["left_item"+str(i) for i in range(6)])
            self.assertEqual([x["color"] for x in found],colors)
    def test_templates_are_reusable_and_not_physical_ids(self):
        detected=pieces(["blue"]*6)
        for p in detected: self.assertEqual(c.recipe_candidates(p),[1])
        p=detected[0];p["color"]="unsupported"
        self.assertEqual(c.recipe_candidates(p),[])
    def test_missing_detection_does_not_invent_rank(self):
        with patch.object(c,"blobs",return_value=pieces(["blue"]*5)):
            with self.assertRaises(c.IdentityError): c.assign_left({})
    def test_skips_and_time_based_continuation(self):
        detected=pieces(["blue","unsupported","blue","blue","blue","blue"])
        policy=c.Policy()
        with patch.object(c,"assign_left",return_value=detected), \
             patch.object(c,"refresh_piece",side_effect=lambda obs,p:copy.deepcopy(p)), \
             patch.object(c,"make_left",side_effect=fake_plan):
            a=policy.act({"obs":observation(2)})
            self.assertEqual(a["item"],"left_item2")
            self.assertEqual(policy.phase,0)
            self.assertEqual(set(policy.skipped),{"left_item0","left_item1"})
            again=policy.act({"obs":observation(2)})
            self.assertEqual(a,again);self.assertEqual(policy.phase,0)
            b=policy.act({"obs":observation(3)})
            self.assertEqual(b["item"],"left_item2")
            self.assertAlmostEqual(b["waypoints"][-1][1],.2)
            self.assertEqual(policy.phase,1)
            policy.act({"obs":observation(4)})
            d=policy.act({"obs":observation(5)})
            self.assertEqual(policy.attempted,["left_item2"])
            self.assertEqual(d["item"],"left_item3");self.assertEqual(policy.phase,0)
    def test_initial_probes_recompute_without_left_state(self):
        def wood(obs,phase):
            q=list(obs["arms"]["right"]["joints"])
            return dict(arm="right",item="right_wood_play_piece",
                        waypoints=[[0.]+q+[.025],[1.]+q+[0.]])
        policy=c.Policy();aobs=observation(0);bobs=observation(0)
        bobs["arms"]["right"]["joints"][0]=.3
        with patch.object(c,"make_wood",side_effect=wood):
            a=policy.act({"obs":aobs});b=policy.act({"obs":bobs})
            again=policy.act({"obs":aobs});reset=c.Policy().act({"obs":aobs})
        self.assertNotEqual(a,b);self.assertEqual(a,again);self.assertEqual(a,reset)
        self.assertIsNone(policy.identities);self.assertIsNone(policy.active)
    def test_budget_never_starts_incomplete_recipe(self):
        policy=c.Policy();policy.identities=pieces(["blue"]*6)
        policy.queue=list(policy.identities)
        with patch.object(c,"make_left") as planner:
            a=policy.act({"obs":observation(18)})
        self.assertEqual(a,{"finish":True});planner.assert_not_called()
    def test_deadline_keeps_target_queued_and_phase_unadvanced(self):
        detected=pieces(["blue"]*6);policy=c.Policy()
        with patch.object(c,"assign_left",return_value=detected), \
             patch.object(c,"refresh_piece",side_effect=lambda obs,p:copy.deepcopy(p)), \
             patch.object(c,"make_left",side_effect=c.PlanningDeadline("synthetic")):
            a=policy.act({"obs":observation(2)})
        self.assertEqual(a["arm"],"right");self.assertEqual(len(policy.queue),6)
        self.assertEqual(policy.phase,0);self.assertIsNone(policy.active)
        self.assertFalse(policy.last_advances);self.assertEqual(policy.skipped,{})

def with_rgb(rgb):
    # Use REAL original RGB-D/calibration, changing only selected RGB bytes.
    # This controlled software perturbation is not a new physical observation.
    obs=copy.deepcopy(c.BASE);out=io.BytesIO()
    Image.fromarray(rgb).save(out,format="PNG")
    obs["cameras"]["left_overhead"]["rgb_png_base64"]=base64.b64encode(out.getvalue()).decode()
    return obs
def violet_pixels(rgb):
    hsv=c.cv2.cvtColor(rgb,c.cv2.COLOR_RGB2HSV)
    roi=np.zeros(hsv.shape[:2],bool);roi[278:301,302:324]=True
    return np.where(roi&(hsv[:,:,1]>90)&(hsv[:,:,2]>65)&
                    (c.hue_delta(hsv[:,:,0],c.HUES["violet"])<11))

class ActualRGBDDetector(unittest.TestCase):
    # No mocking: decode PNG and axial depth, apply calibration, segment,
    # group surfaces, classify color and assign rank from the original snapshot.
    def test_original_baseline_has_six_annotated_physical_pieces(self):
        found=c.blobs(c.BASE,include_unknown=True)
        self.assertEqual(len(found),6,[(x["color"],x["uv"].tolist()) for x in found])
        matched=[]
        for uv,color in zip(c.SEEDS,c.COLORS):
            idx=min(range(len(found)),key=lambda i:np.linalg.norm(found[i]["uv"]-uv))
            self.assertLess(np.linalg.norm(found[idx]["uv"]-uv),8.)
            self.assertEqual(found[idx]["color"],color)
            matched.append(idx)
        self.assertEqual(len(set(matched)),6)
        ranked=c.assign_left(c.BASE)
        self.assertEqual([x["item"] for x in ranked],["left_item"+str(i) for i in range(6)])
        self.assertEqual([x["color"] for x in ranked],c.COLORS)
        # Explicit regression for the image-inspected scene component.
        clutter=np.array([.1576,1.9724,.7900])
        self.assertTrue(all(np.linalg.norm(x["p"]-clutter)>.12 for x in found))
    def test_unknown_hue_facets_do_not_duplicate_a_real_object(self):
        _,rgb,_=c.camera_arrays(c.BASE,"left_overhead")
        yy,xx=violet_pixels(rgb)
        self.assertGreater(len(xx),20)
        # Half of the actual violet image pixels change to an unsupported hue.
        # XYZ and silhouette remain the original observed RGB-D geometry.
        rgb[yy[::2],xx[::2]]=[0,220,120]
        variant=with_rgb(rgb)
        found=c.assign_left(variant)
        self.assertEqual(len(found),6)
        violet=[p for p in found if p["color"]=="violet"]
        self.assertEqual(len(violet),1)
        self.assertLess(np.linalg.norm(violet[0]["uv"]-np.array([312,289])),8.)
        self.assertEqual(violet[0]["item"],"left_item4")
    def test_missing_real_image_object_is_not_padded(self):
        _,rgb,_=c.camera_arrays(c.BASE,"left_overhead")
        # Remove ALL saturated pixels in the violet object's isolated ROI;
        # camera depth is still real, but there is no supported color evidence.
        rgb[278:301,302:324]=[205,245,225]
        variant=with_rgb(rgb)
        self.assertEqual(len(c.blobs(variant,include_unknown=True)),5)
        with self.assertRaises(c.IdentityError): c.assign_left(variant)
if __name__=="__main__": unittest.main()
