# Player movement tracking

Approved in chat: extend the existing player detector with temporal visual movement classification, rather than training a separate pose model.

Recognize visible running, jumping, and rolling while preserving provisional lane tracking. A roll must be recognized from image appearance and temporal evidence, not merely a keypress or an assumed bounding-box ratio. Missing, stale, invalid, or ambiguous observations must reset or return UNKNOWN. Pose does not certify track support or ground contact; ON_TRAIN requires separate evidence.

Keep existing model weights, labels, observation dimensions, and keyboard behavior. Use OpenCV, NumPy and existing detector outputs. Validate the documented roll and jump recordings, upright negative frames, temporal resets, invalid inputs, lane transitions, and both live/replay consumers. Document measured results and limitations; do not claim universal perfection from selected clips.

Alternative: a separate trained pose detector could generalize better, but requires a substantially larger labeled movement dataset. The approved first step reuses the existing detector and available recordings.
