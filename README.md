[![Actions Status](https://github.com/rafaelschipiura/Math-Linalg/actions/workflows/test.yml/badge.svg)](https://github.com/rafaelschipiura/Math-Linalg/actions)

class Identity
--------------

Dimension-polymorphic multiplicative identity for matrix/linear operations ([mm] () === Identity).

### method of-size

```raku
method of-size(
    Int $n where { ... },
    Numeric :$of where { ... } = Int,
    Bool :$fast = Bool::False
) returns Math::Linalg::Types::TypedMatrix
```

Materialize a concrete n x n typed shaped identity matrix (Int @[n;n] by default, or :of(T) / :fast).

### sub eye

```raku
sub eye(
    |
) returns Mu
```

Construct a concrete n x n typed shaped identity matrix (Array[Int] by default; :of(T) or array[num64] when :fast).

### sub fast

```raku
sub fast(
    |
) returns Mu
```

Execute &block with dynamic $*FAST-MATH = True (opting into native BLAS/LAPACK SIMD).

### sub linalg-backend

```raku
sub linalg-backend(
    |
) returns Mu
```

Return the active linear algebra backend name ('openblas-lapack', 'blas-lapack', or 'pure-raku').

### sub dot

```raku
sub dot(
    |
) returns Mu
```

Conjugate-linear inner product sum(conj(a_i) * b_i) of two 1D vectors.

### sub norm

```raku
sub norm(
    |
) returns Mu
```

Vector p-norm (default :ord(2) Euclidean/Hermitian norm -> Num:D; exact Int/Rat on :ord(1) and :ord(Inf)).

### sub matvec

```raku
sub matvec(
    |
) returns Mu
```

Matrix-vector product A * x returning tightly-typed TypedVector.

### sub matmul

```raku
sub matmul(
    |
) returns Mu
```

Matrix-matrix product A * B returning tightly-typed TypedMatrix (or Identity on 0-arg monoid unit).

### sub infix:<mm>

```raku
sub infix:<mm>(
    |
) returns Mu
```

ASCII Texas operator alias for matrix multiplication (A mm B), multiplicative precedence matching *.

### sub transpose

```raku
sub transpose(
    |
) returns Mu
```

Matrix transpose A^T (or conjugate transpose A^H when :conj) returning TypedMatrix.

### sub adjoint

```raku
sub adjoint(
    |
) returns Mu
```

Conjugate transpose (Hermitian adjoint) A^H = transpose(A, :conj).

### sub lu

```raku
sub lu(
    |
) returns Mu
```

Partial-pivoting LU decomposition P * A = L * U returning a reusable typed LU factorization object.

### sub solve

```raku
sub solve(
    |
) returns Mu
```

Solve linear system A * x = b (or least-squares via QR/SVD Factorization) with explicit Vector/Matrix dispatch.

### sub inv

```raku
sub inv(
    |
) returns Mu
```

Matrix inverse A^-1 returning TypedMatrix (or Identity for Identity).

### sub det

```raku
sub det(
    |
) returns Mu
```

Matrix determinant det(A) returning exact Int / Rat / FatRat / Complex / Num.

### sub cholesky

```raku
sub cholesky(
    |
) returns Mu
```

Cholesky factorization A = L * L^H for real SPD or complex HPD matrices returning typed Cholesky.

### sub qr

```raku
sub qr(
    |
) returns Mu
```

Reduced QR decomposition A = Q * R returning typed QR factorization (supports ($Q, $R) destructuring and .solve).

### sub svd

```raku
sub svd(
    |
) returns Mu
```

Thin Singular Value Decomposition A = U * diag(S) * Vt returning typed SVD factorization.

### sub eigh

```raku
sub eigh(
    |
) returns Mu
```

Symmetric / Hermitian eigendecomposition A = V * diag(values) * V^H returning typed Eigen factorization.

NAME
====

Math::Linalg - Explicitly-typed, exact-first Raku Linear Algebra with Complex & BLAS/LAPACK (SIMD) kernels

SYNOPSIS
========

```raku
use Math::Linalg;

# Exact rational/integer linear algebra returning tightly-typed Raku shaped arrays:
my @x := solve([[2, 1], [1, 2]], [1, 0]);   # Array[Rat] shape (2,) -> [<2/3>, <-1/3>]
my @P := [[1, 2], [3, 4]] mm [[5, 6], [7, 8]]; # Array[Int] shape (2, 2)

# Typed reusable Factorizations (LU, Cholesky, QR, SVD, Eigen) with destructuring & .solve:
my $qr = qr([[1e0, 2e0], [3e0, 4e0], [5e0, 6e0]]);
my ($Q, $R) = $qr;
my @lsq := $qr.solve([1e0, 2e0, 3e0]);

# Full Complex & Hermitian support (conjugate-linear dot, zgemm, zheev, zgesdd):
my $ip = dot([1 + 2i, 3], [4, 5 - 1i]);     # 19 - 11i
my ($w, $V) = eigh([[2, 1 - 1i], [1 + 1i, 3]]); # real eigenvalues [1e0, 4e0], unitary V
```

DESCRIPTION
===========

`Math::Linalg` provides explicitly-typed, exact-first Linear Algebra for Raku using Raku's multi-dispatch, `subset` constraints (`PositiveInt`, `VectorInput`, `MatrixInput`, `TypedVector`, `TypedMatrix`), parametric buffer roles (`VectorBuffer[::T]`, `MatrixBuffer[::T]`, `ContiguousBuffer`), and typed factorization objects (`LU`, `Cholesky`, `QR`, `SVD`, `Eigen`), backed by OpenBLAS / reference BLAS + LAPACK (real `d*` and complex `z*`) and a zero-dependency `PureRakuBackend`.

AUTHOR
======

Rafael Alisson Schipiura <rafaelschipiura@gmail.com>

COPYRIGHT AND LICENSE
=====================

Copyright 2026 Rafael Alisson Schipiura

This library is free software; you can redistribute it and/or modify it under the Artistic License 2.0.

