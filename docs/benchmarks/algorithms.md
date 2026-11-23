---
hide:
  - toc
---

# Individual algorithms

Every published row of the six algorithms (RNEA, ABA, CRBA, the inverse mass matrix, constrained ABA and the centroidal map and momentum), with their dense derivatives, JVPs and VJPs, on every library that has them. Each row has a tab per batch size (1, 128 and 4,096 robots) and one with the whole batch sweep of every model.

- **CPU tables** are double precision, nanoseconds per robot, compute only (inputs and outputs in host memory). `CPU` and `Pinocchio` are one robot on one thread (a batch through them costs the same per robot); `CPU <N>T` and `Pinocchio <N>T` loop over the batch on N threads, one robot per call; `SIMD` is Articulus's packed batch on 1, 8 or 16 threads; frax and Bard run on 1, 8 or 16 threads of their framework.
- **GPU tables** are compute (inputs resident on the device, results left there), in single and double precision; the end-to-end times (host inputs to host outputs) are in the collapsible below each.
- Rows are the model variants at their nominal pose (Go2 standing, the others neutral); the same tables at one random configuration are in a collapsible. Empty columns are schemes the library does not have (see [Methodology](methodology.md)).

## RNEA

### Inverse dynamics (`RNEA`)

<!-- bench:begin algo-RNEA -->
<!-- bench:end algo-RNEA -->

### Dense derivatives (`RNEA-deriv`)

<!-- bench:begin algo-RNEA-deriv -->
<!-- bench:end algo-RNEA-deriv -->

### JVP (`RNEA-jvp`)

<!-- bench:begin algo-RNEA-jvp -->
<!-- bench:end algo-RNEA-jvp -->

### VJP (`RNEA-vjp`)

<!-- bench:begin algo-RNEA-vjp -->
<!-- bench:end algo-RNEA-vjp -->

## ABA

### Forward dynamics (`ABA`)

<!-- bench:begin algo-ABA -->
<!-- bench:end algo-ABA -->

### Dense derivatives (`ABA-deriv`)

<!-- bench:begin algo-ABA-deriv -->
<!-- bench:end algo-ABA-deriv -->

### JVP (`ABA-jvp`)

<!-- bench:begin algo-ABA-jvp -->
<!-- bench:end algo-ABA-jvp -->

### VJP (`ABA-vjp`)

<!-- bench:begin algo-ABA-vjp -->
<!-- bench:end algo-ABA-vjp -->

## CRBA

### Mass matrix (`CRBA`)

<!-- bench:begin algo-CRBA -->
<!-- bench:end algo-CRBA -->

### M x (the JVP) (`M-matvec`)

<!-- bench:begin algo-M-matvec -->
<!-- bench:end algo-M-matvec -->

### VJP of M x (`M-matvec-vjp`)

<!-- bench:begin algo-M-matvec-vjp -->
<!-- bench:end algo-M-matvec-vjp -->

## Minv

### Inverse mass matrix (`Minv`)

<!-- bench:begin algo-Minv -->
<!-- bench:end algo-Minv -->

### M^-1 x (the JVP) (`Minv-matvec`)

<!-- bench:begin algo-Minv-matvec -->
<!-- bench:end algo-Minv-matvec -->

### VJP of M^-1 x (`Minv-matvec-vjp`)

<!-- bench:begin algo-Minv-matvec-vjp -->
<!-- bench:end algo-Minv-matvec-vjp -->

## Constrained ABA

### Forward dynamics under contacts (`Constrained-ABA`)

<!-- bench:begin algo-Constrained-ABA -->
<!-- bench:end algo-Constrained-ABA -->

### Dense derivatives (`Constrained-ABA-deriv`)

<!-- bench:begin algo-Constrained-ABA-deriv -->
<!-- bench:end algo-Constrained-ABA-deriv -->

### JVP (`Constrained-ABA-jvp`)

<!-- bench:begin algo-Constrained-ABA-jvp -->
<!-- bench:end algo-Constrained-ABA-jvp -->

### VJP (`Constrained-ABA-vjp`)

<!-- bench:begin algo-Constrained-ABA-vjp -->
<!-- bench:end algo-Constrained-ABA-vjp -->

## Centroidal dynamics

### Centroidal map A_G (`AG`)

<!-- bench:begin algo-AG -->
<!-- bench:end algo-AG -->

### Centroidal momentum (`CMM`)

<!-- bench:begin algo-CMM -->
<!-- bench:end algo-CMM -->

### Centroidal momentum JVP (`CMM-jvp`)

<!-- bench:begin algo-CMM-jvp -->
<!-- bench:end algo-CMM-jvp -->

### Centroidal momentum VJP (`CMM-vjp`)

<!-- bench:begin algo-CMM-vjp -->
<!-- bench:end algo-CMM-vjp -->

### Centroidal dynamics derivatives (`Centroidal-deriv`)

<!-- bench:begin algo-Centroidal-deriv -->
<!-- bench:end algo-Centroidal-deriv -->
