# Experiment Design

## Phase 1: Measurement (Weeks 1-4)

**Question**: How much does a COCO-pre-trained model degrade on Nigerian/African road data?

**Setup**:
- Model: YOLOv8-nano (pre-trained on COCO)
- Data: Partner's YouTube extraction pipeline output
- Split: 70/15/15 train/val/test
- Metrics: mAP@50, mAP@50-95, per-class AP

**Expected output**: A table showing per-class performance drop. If motorcycles, road signs, or pedestrians show >15% mAP drop, that confirms the OOD hypothesis.

## Phase 2: Failure Analysis (Weeks 5-8)

**Question**: Which failure modes dominate?

**Setup**:
- Collect all false negatives from Phase 1
- Categorize: occlusion, lighting, road type, object scale, object class
- Visualize: confusion matrix, per-image breakdown

**Output**: Taxonomy of failure modes specific to African road conditions.

## Phase 3: Mitigation (Weeks 9-12)

**Question**: Can fine-tuning on a small African dataset close the gap?

**Setup**:
- Fine-tune YOLOv8 on Phase 1 training split
- Compare: COCO baseline vs fine-tuned on the same test set
- Also try: data augmentation (simulated potholes, dust, unusual lighting)

**Output**: Before/after metrics showing how much fine-tuning recovers.

## Success Criteria

| Phase | Deliverable | Metric |
|-------|-------------|--------|
| 1 | Baseline evaluation table | mAP drop quantified |
| 2 | Failure taxonomy | Top 3 failure modes identified |
| 3 | Mitigation results | Gap reduced by >50%? |

## Open Questions

- Which classes are most affected? (hypothesis: motorcycles, unpaved roads, animals)
- How much data is enough? (pilot: 500 images, scale if promising)
- Does synthetic augmentation help or hurt?
