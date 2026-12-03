Implement reliable player movement classification in the existing Subway Surfers RL pipeline.

Currently, the player detector locates the character, but movement classification always returns `UNKNOWN`.

### 1. Implement movement tracking

Recognize the following states:

- `RUNNING`: Normal ground-level running.
- `JUMPING`: Takeoff, ascent, apex and descent.
- `ROLLING`: Rolling or ducking.
- `ON_TRAIN`: Running on top of a train.
- `UNKNOWN`: Insufficient or unreliable evidence.

Reuse the existing player detector, bounding boxes, obstacle detections and temporal information. Examine existing gameplay recordings before deciding on the classification method.

Consider bounding-box dimensions, aspect ratio, vertical position, velocity, character appearance and nearby train geometry.

Use actual timestamps and consecutive observations to maintain temporal consistency. Account for camera movement, lane changes, occlusion and detection noise.

Do not assume that pressing a key means the corresponding movement successfully occurred.

### 2. Integration

Integrate movement tracking directly into the existing player tracking pipeline.

- Populate the five existing movement features in the 244-feature observation vector.
- Preserve the observation dimensions and field ordering.
- Ensure consistent behavior across live observation, replay and RL.
- Reset movement history between episodes.
- Keep UNKNOWN when evidence is insufficient.
- Do not modify DQN action selection, rewards or architecture.

### 3. Testing

Use existing original gameplay recordings to develop and evaluate the classifier offline.

Test all four movement states across different gameplay conditions. Measure classification accuracy, per-class precision and recall, UNKNOWN frequency, recognition delay and additional processing latency.

Separate development and evaluation footage wherever possible. Do not claim accuracy based solely on synthetic tests or classification coverage.

Run the complete existing test suite.

### 4. Constraints

- Keep everything as simple and computationally efficient as possible.
- Reuse existing code and integrate functionality wherever possible.
- Avoid unnecessary files, dependencies, models and abstractions.
- Do not restore the removed rail-based geometry system.
- Do not modify unrelated functionality.
- Do not initiate live gameplay or keyboard control without my permission.
- Work exclusively on `main`. No branches.
- Make one consolidated commit.

### 5. Final report

Explain what was implemented, how it works, measured performance, remaining weaknesses, checkpoint compatibility implications and any local testing I need to perform.

The goal is reliable, lightweight movement recognition that provides useful information to the DQN. Prioritize actual accuracy over forcing every observation into a known movement category.