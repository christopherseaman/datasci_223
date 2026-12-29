# Fashion-MNIST assignment split

The images are from the published Fashion-MNIST training files, [upstream commit b2617bb](https://github.com/zalandoresearch/fashion-mnist/tree/b2617bb6d3ffa2e429640350f613e3291e10b141/data/fashion). See [the license](LICENSE). The lecture demos sample from the separate upstream test file.

The original training-row indices are item IDs. The subset uses only sandals (original label 5, here 0) and sneakers (original label 7, here 1). NumPy 2.2.6's `default_rng(22305)` permuted the source indices of each class in that order. The first 500 rows per class form training, the next 150 per class form validation, and the next 150 per class form test. Each resulting split was permuted with the same generator in train, validation, test order.

Each array stores `ids` and `images` of shape rows × 28 × 28. Train and validation also store `labels`. The test labels are part of the grader fixture. The source image archive has SHA-256 `3aede38d61863908ad78613f6a32ed271626dd12800ba2636569512369268a84`. The label archive has SHA-256 `a04f17134ac03560a47e3764e11b92fc97de4d1bfaf8ba1a3aa29af54cc90845`.
