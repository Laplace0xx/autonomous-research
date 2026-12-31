"""Checks of the independent pilot raw-prediction scoring helpers."""

import pytest

from experiments.figshare_pilot_comparison.verify_private_yolov8n import (
    average_precision, operating_counts, verify
)


def test_perfect_detection():
    samples=[{'image_id':'test','ground_truth':[{'class_id':1,'box':[.1,.1,.9,.9]}],
              'predictions':[{'class_id':1,'box':[.1,.1,.9,.9],'score':.8}]}]
    assert average_precision(samples,1,.5)==1
    assert operating_counts(samples,.5)[1]=={'tp':1,'fp':0,'fn':0}


def test_false_positive_above_true_positive_reduces_ap():
    samples=[{'image_id':'test','ground_truth':[{'class_id':1,'box':[.1,.1,.3,.3]}],
              'predictions':[{'class_id':1,'box':[.6,.6,.8,.8],'score':.9},
                             {'class_id':1,'box':[.1,.1,.3,.3],'score':.8}]}]
    assert average_precision(samples,1,.5)==pytest.approx(.5)
    assert operating_counts(samples,.5)[1]=={'tp':1,'fp':1,'fn':0}


def test_public_private_hash_is_recorded():
    from json import loads
    from pathlib import Path
    r=Path(__file__).resolve().parent.parent/'experiments/figshare_pilot_comparison/results/yolov8n_raw_verification.json'
    obj=loads(r.read_text())
    assert len(obj['raw_predictions_sha256'])==64
    assert obj['image_count']==44
    assert obj['mapped_prediction_count']==1823
    assert obj['ground_truth_box_count']==44
