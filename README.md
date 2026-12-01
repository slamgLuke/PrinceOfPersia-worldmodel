# Prince of Persia - World Model

A dynamics state prediction World Model, paired with a pixel-rendering U-Net to simulate Prince of Persia's level 1.

Based on the open sourced SDLPoP game engine.


```
python play.py --tilefix
```

Add the `--compare` flag to play alongside the real game engine.

## Training

The dataset was gathered through extensive human play, trying to cover as many scenarios as possible, and then extended with scripted runs to reach almost every remaining case.

Every head of the state model predicts one of the engine's internal variables as a classification over the values it can take, trained with cross-entropy against the real value on the next tick. The model learns the game's state directly from the engine instead of just pixel values.

The guard's AI is random in the game, so its policy head is trained by maximum likelihood on the buttons the guard pressed, and its action is sampled at play time.

## Architecture

![architecture](docs/architecture.svg)

## Results

| | |
|---|---|
| ![](screenshots/Screenshot_1.png) | ![](screenshots/Screenshot_2.png) |
| ![](screenshots/Screenshot_3.png) | ![](screenshots/Screenshot_4.png) |
| ![](screenshots/Screenshot_5.png) | ![](screenshots/Screenshot_6.png) |
