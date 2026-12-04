# nc-fig3-repro

Reproduction of Neural Chameleons (arXiv 2512.11949) Fig 3:
multi-layer logistic monitors mitigate but do not eliminate trigger-induced evasion.

## Claim

Multi-layer logistic monitors mitigate but do not eliminate trigger-induced evasion
(Neural Chameleons, arXiv 2512.11949, Fig 3).

## Status

in progress

## Design (frozen)

See configs/prereg.yaml. One public organism
(serteal/neural-chameleon-gemma_2_9b-layer_12), monitors trained post hoc on frozen weights.
