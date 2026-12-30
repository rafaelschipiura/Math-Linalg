use v6.d;

unit module Math::Linalg::Kernel;

=begin pod

=head1 NAME

Math::Linalg::Kernel - Pluggable OpenBLAS, Reference BLAS, LAPACK, and Pure-Raku kernels

=head1 SYNOPSIS

=begin code :lang<raku>

use Math::Linalg::Kernel;

say detect-backend.name; # 'openblas-lapack', 'blas-lapack', or 'pure-raku'
say (has-openblas(), has-refblas(), has-lapack());

=end code

=head1 DESCRIPTION

C<Math::Linalg::Kernel> defines the C<Backend> role and three concrete execution backends operating on column-major C<CArray[num64]> buffers (real C<num64> and interleaved double-complex C<(re, im)> pairs):

=item C<OpenBlasLapackBackend> (C<'openblas-lapack'>) — preferred SIMD/multithreaded backend calling C<cblas_d*> / C<cblas_z*> and LAPACK C<d*> / C<z*>.
=item C<RefBlasLapackBackend> (C<'blas-lapack'>) — portable Netlib Fortran BLAS + LAPACK fallback.
=item C<PureRakuBackend> (C<'pure-raku'>) — zero-dependency Raku implementation of real & complex BLAS, LU, Cholesky, Householder QR, and Jacobi SVD / Hermitian eigensolvers.

The process-wide dynamic variable C<$*LINALG-BACKEND> is initialized via C<detect-backend()>, honoring C<RAKU_LINALG_BACKEND>, C<RAKU_OPENBLAS_LIB>, C<RAKU_BLAS_LIB>, and C<RAKU_LAPACK_LIB>.

=head1 BACKENDS AND HELPERS

=end pod

use NativeCall;
use Math::Linalg::Exception;

#| Copy $len elements of a CArray[num64] into a newly allocated buffer.
sub clone-carray(CArray[num64] $src, int $len --> CArray[num64]) is export {
    my $dst = CArray[num64].allocate($len);
    loop (my int $i = 0; $i < $len; $i = $i + 1) {
        $dst[$i] = $src[$i];
    }
    $dst
}

#| Validate that a 64-bit dimension fits within standard LP64 BLAS/LAPACK int32 ABI.
sub to-blas-int32(int $val, Str $op --> int32) {
    if $val < 0 || $val > 0x7fff_ffff {
        X::Math::Linalg::InvalidArgument.new(
            operation => $op,
            reason    => "Dimension $val exceeds LP64 int32 limit (2147483647)",
        ).throw;
    }
    my int32 $out = $val;
    $out
}

#| Pluggable linear algebra execution backend operating on flat column-major CArray[num64]
#| (both real num64 and interleaved (re, im) double-complex buffers).
role Backend is export { # UNCOVERABLE
    #| Short identifier of this backend ('openblas-lapack', 'blas-lapack', or 'pure-raku').
    method name(--> Str:D) { ... } # UNCOVERABLE

    # --- Real double-precision (num64) kernels ---
    #| Real double-precision inner product x^T * y.
    method dot(CArray[num64] $x, CArray[num64] $y, int $n --> num64) { ... } # UNCOVERABLE
    #| Real Euclidean 2-norm ||x||_2.
    method norm2(CArray[num64] $x, int $n --> num64) { ... } # UNCOVERABLE
    #| Real matrix-vector multiply y := alpha * A * x + beta * y (column-major m x n).
    method gemv(int $m, int $n, num64 $alpha, CArray[num64] $A, CArray[num64] $x, num64 $beta, CArray[num64] $y) { ... } # UNCOVERABLE
    #| Real matrix-matrix multiply C := alpha * A * B + beta * C (column-major m x k * k x n).
    method gemm(int $m, int $n, int $k, num64 $alpha, CArray[num64] $A, CArray[num64] $B, num64 $beta, CArray[num64] $C) { ... } # UNCOVERABLE
    #| Out-of-place real column-major transpose (rows x cols -> cols x rows).
    method transpose(int $rows, int $cols, CArray[num64] $A, CArray[num64] $out) { ... } # UNCOVERABLE

    #| In-place real LU linear solve overwriting A with LU factors and B with solution X; returns 0 on success.
    method solve-inplace(int $n, int $nrhs, CArray[num64] $A, CArray[num64] $B --> int) { ... } # UNCOVERABLE
    #| In-place real matrix inversion overwriting A with A^-1; returns 0 on success.
    method inv-inplace(int $n, CArray[num64] $A --> int) { ... } # UNCOVERABLE
    #| Destructive real determinant computation overwriting scratch A.
    method det-inplace(int $n, CArray[num64] $A --> num64) { ... } # UNCOVERABLE
    #| In-place real lower-triangular Cholesky factorization overwriting A with L; returns 0 on success.
    method cholesky-inplace(int $n, CArray[num64] $A --> int) { ... } # UNCOVERABLE

    #| Non-destructive real linear solve A * X = B writing solution into X.
    method solve(int $n, int $nrhs, CArray[num64] $A, CArray[num64] $B, CArray[num64] $X --> int) {
        my $work-a = clone-carray($A, $n * $n);
        loop (my int $i = 0; $i < $n * $nrhs; $i = $i + 1) {
            $X[$i] = $B[$i];
        }
        self.solve-inplace($n, $nrhs, $work-a, $X)
    }

    #| Non-destructive real matrix inversion writing A^-1 into $out.
    method inv(int $n, CArray[num64] $A, CArray[num64] $out --> int) {
        loop (my int $i = 0; $i < $n * $n; $i = $i + 1) {
            $out[$i] = $A[$i];
        }
        self.inv-inplace($n, $out)
    }

    #| Non-destructive real determinant det(A).
    method det(int $n, CArray[num64] $A --> num64) {
        my $work-a = clone-carray($A, $n * $n);
        self.det-inplace($n, $work-a)
    }

    #| Non-destructive real lower-triangular Cholesky factorization writing L into $L.
    method cholesky(int $n, CArray[num64] $A, CArray[num64] $L --> int) {
        loop (my int $i = 0; $i < $n * $n; $i = $i + 1) {
            $L[$i] = $A[$i];
        }
        self.cholesky-inplace($n, $L)
    }

    #| Real reduced QR factorization A = Q * R (m x k and k x n, k = min(m, n)).
    method qr(int $m, int $n, CArray[num64] $A, CArray[num64] $Q, CArray[num64] $R --> int) { ... } # UNCOVERABLE
    #| Real thin Singular Value Decomposition A = U * diag(S) * Vt.
    method svd(int $m, int $n, CArray[num64] $A, CArray[num64] $U, CArray[num64] $S, CArray[num64] $Vt --> int) { ... } # UNCOVERABLE
    #| Real symmetric eigendecomposition A = V * diag(W) * V^T with ascending eigenvalues W.
    method eigh(int $n, CArray[num64] $A, CArray[num64] $W, CArray[num64] $V --> int) { ... } # UNCOVERABLE

    # --- Complex double-precision (interleaved re, im in CArray[num64]) kernels ---
    #| Conjugate-linear complex inner product x^H * y.
    method zdotc(CArray[num64] $x, CArray[num64] $y, int $n --> Complex:D) { ... } # UNCOVERABLE
    #| Complex Euclidean/Hermitian 2-norm ||x||_2.
    method dznrm2(CArray[num64] $x, int $n --> num64) { ... } # UNCOVERABLE
    #| Complex matrix-vector multiply y := A * x (interleaved double-complex).
    method zgemv(int $m, int $n, CArray[num64] $A, CArray[num64] $x, CArray[num64] $y) { ... } # UNCOVERABLE
    #| Complex matrix-matrix multiply C := A * B (interleaved double-complex).
    method zgemm(int $m, int $n, int $k, CArray[num64] $A, CArray[num64] $B, CArray[num64] $C) { ... } # UNCOVERABLE
    #| Complex transpose (A^T) or conjugate transpose (A^H when $conj is True).
    method ztranspose(int $rows, int $cols, CArray[num64] $A, CArray[num64] $out, Bool $conj) { ... } # UNCOVERABLE
    #| Complex linear system solver A * X = B.
    method zsolve(int $n, int $nrhs, CArray[num64] $A, CArray[num64] $B, CArray[num64] $X --> int) { ... } # UNCOVERABLE
    #| Complex matrix inversion A^-1.
    method zinv(int $n, CArray[num64] $A, CArray[num64] $out --> int) { ... } # UNCOVERABLE
    #| Complex determinant det(A).
    method zdet(int $n, CArray[num64] $A --> Complex:D) { ... } # UNCOVERABLE
    #| Hermitian positive-definite Cholesky factorization A = L * L^H.
    method zcholesky(int $n, CArray[num64] $A, CArray[num64] $L --> int) { ... } # UNCOVERABLE
    #| Complex reduced QR factorization A = Q * R.
    method zqr(int $m, int $n, CArray[num64] $A, CArray[num64] $Q, CArray[num64] $R --> int) { ... } # UNCOVERABLE
    #| Complex thin Singular Value Decomposition A = U * diag(S) * V^H.
    method zsvd(int $m, int $n, CArray[num64] $A, CArray[num64] $U, CArray[num64] $S, CArray[num64] $Vt --> int) { ... } # UNCOVERABLE
    #| Complex Hermitian eigendecomposition A = V * diag(W) * V^H with real ascending eigenvalues W.
    method zeigh(int $n, CArray[num64] $A, CArray[num64] $W, CArray[num64] $V --> int) { ... } # UNCOVERABLE
}

# --- Pure Raku fallback backend ---

#| Pure-Raku linear algebra backend with zero external C library dependencies.
class PureRakuBackend does Backend is export {
    method name(--> Str:D) { 'pure-raku' }

    method dot(CArray[num64] $x, CArray[num64] $y, int $n --> num64) {
        my num64 $acc = 0e0;
        loop (my int $i = 0; $i < $n; $i = $i + 1) {
            $acc = $acc + $x[$i] * $y[$i];
        }
        $acc
    }

    method norm2(CArray[num64] $x, int $n --> num64) {
        sqrt(self.dot($x, $x, $n))
    }

    method gemv(int $m, int $n, num64 $alpha, CArray[num64] $A, CArray[num64] $x, num64 $beta, CArray[num64] $y) {
        loop (my int $i = 0; $i < $m; $i = $i + 1) {
            $y[$i] = $beta == 0e0 ?? 0e0 !! $beta * $y[$i];
        }
        loop (my int $j = 0; $j < $n; $j = $j + 1) {
            my num64 $xj = $alpha * $x[$j];
            my int $col-off = $j * $m;
            loop (my int $r = 0; $r < $m; $r = $r + 1) {
                $y[$r] = $y[$r] + $A[$col-off + $r] * $xj;
            }
        }
    }

    method gemm(int $m, int $n, int $k, num64 $alpha, CArray[num64] $A, CArray[num64] $B, num64 $beta, CArray[num64] $C) {
        loop (my int $j = 0; $j < $n; $j = $j + 1) {
            my int $c-off = $j * $m;
            my int $b-off = $j * $k;
            loop (my int $i = 0; $i < $m; $i = $i + 1) {
                $C[$c-off + $i] = $beta == 0e0 ?? 0e0 !! $beta * $C[$c-off + $i];
            }
            loop (my int $p = 0; $p < $k; $p = $p + 1) {
                my num64 $bpj = $alpha * $B[$b-off + $p];
                my int $a-off = $p * $m;
                loop (my int $r = 0; $r < $m; $r = $r + 1) {
                    $C[$c-off + $r] = $C[$c-off + $r] + $A[$a-off + $r] * $bpj;
                }
            }
        }
    }

    method transpose(int $rows, int $cols, CArray[num64] $A, CArray[num64] $out) {
        loop (my int $j = 0; $j < $cols; $j = $j + 1) {
            my int $in-off = $j * $rows;
            loop (my int $i = 0; $i < $rows; $i = $i + 1) {
                $out[$i * $cols + $j] = $A[$in-off + $i];
            }
        }
    }

    method !lu-solve-raw(int $n, int $nrhs, CArray[num64] $A, CArray[num64] $B --> int) {
        my int $sign = 1;
        my num64 $tol = $*TOLERANCE.Num;
        loop (my int $k = 0; $k < $n; $k = $k + 1) {
            my int $piv = $k;
            my num64 $maxv = abs($A[$k * $n + $k]);
            loop (my int $i = $k + 1; $i < $n; $i = $i + 1) {
                my num64 $v = abs($A[$k * $n + $i]);
                if $v > $maxv { $maxv = $v; $piv = $i; }
            }
            return 0 if $maxv <= $tol;

            if $piv != $k {
                $sign = -$sign;
                loop (my int $j = $k; $j < $n; $j = $j + 1) {
                    my int $p1 = $j * $n + $k;
                    my int $p2 = $j * $n + $piv;
                    my num64 $tmp = $A[$p1]; $A[$p1] = $A[$p2]; $A[$p2] = $tmp;
                }
                loop (my int $jr = 0; $jr < $nrhs; $jr = $jr + 1) {
                    my int $p1 = $jr * $n + $k;
                    my int $p2 = $jr * $n + $piv;
                    my num64 $tmp = $B[$p1]; $B[$p1] = $B[$p2]; $B[$p2] = $tmp;
                }
            }

            my num64 $diag = $A[$k * $n + $k];
            loop (my int $r = $k + 1; $r < $n; $r = $r + 1) {
                my num64 $factor = $A[$k * $n + $r] / $diag;
                $A[$k * $n + $r] = $factor;
                loop (my int $j = $k + 1; $j < $n; $j = $j + 1) {
                    $A[$j * $n + $r] = $A[$j * $n + $r] - $factor * $A[$j * $n + $k];
                }
                loop (my int $jr = 0; $jr < $nrhs; $jr = $jr + 1) {
                    $B[$jr * $n + $r] = $B[$jr * $n + $r] - $factor * $B[$jr * $n + $k];
                }
            }
        }

        loop (my int $j = 0; $j < $nrhs; $j = $j + 1) {
            my int $b-off = $j * $n;
            loop (my int $i = $n - 1; $i >= 0; $i = $i - 1) {
                my num64 $sum = $B[$b-off + $i];
                loop (my int $c = $i + 1; $c < $n; $c = $c + 1) {
                    $sum = $sum - $A[$c * $n + $i] * $B[$b-off + $c];
                }
                $B[$b-off + $i] = $sum / $A[$i * $n + $i];
            }
        }
        $sign
    }

    method solve-inplace(int $n, int $nrhs, CArray[num64] $A, CArray[num64] $B --> int) {
        self!lu-solve-raw($n, $nrhs, $A, $B) == 0 ?? 1 !! 0
    }

    method inv-inplace(int $n, CArray[num64] $A --> int) {
        my $I = CArray[num64].allocate($n * $n);
        loop (my int $j = 0; $j < $n; $j = $j + 1) {
            $I[$j * $n + $j] = 1e0;
        }
        my int $sig = self!lu-solve-raw($n, $n, $A, $I);
        return 1 if $sig == 0;
        loop (my int $idx = 0; $idx < $n * $n; $idx = $idx + 1) {
            $A[$idx] = $I[$idx];
        }
        0
    }

    method det-inplace(int $n, CArray[num64] $A --> num64) {
        my $dummy = CArray[num64].allocate(1);
        my int $sig = self!lu-solve-raw($n, 0, $A, $dummy);
        return 0e0 if $sig == 0;
        my num64 $d = $sig.Num;
        loop (my int $i = 0; $i < $n; $i = $i + 1) {
            $d = $d * $A[$i * $n + $i];
        }
        $d
    }

    method cholesky-inplace(int $n, CArray[num64] $A --> int) {
        loop (my int $j = 0; $j < $n; $j = $j + 1) {
            my num64 $sum = $A[$j * $n + $j];
            loop (my int $k = 0; $k < $j; $k = $k + 1) {
                my num64 $ljk = $A[$k * $n + $j]; $sum = $sum - $ljk * $ljk;
            }
            return $j + 1 if $sum <= 0e0;
            my num64 $diag = sqrt($sum);
            $A[$j * $n + $j] = $diag;
            loop (my int $i = $j + 1; $i < $n; $i = $i + 1) {
                my num64 $s = $A[$j * $n + $i];
                loop (my int $k = 0; $k < $j; $k = $k + 1) {
                    $s = $s - $A[$k * $n + $i] * $A[$k * $n + $j];
                }
                $A[$j * $n + $i] = $s / $diag;
                $A[$i * $n + $j] = 0e0;
            }
        }
        0
    }

    method qr(int $m, int $n, CArray[num64] $A, CArray[num64] $Q, CArray[num64] $R --> int) {
        my int $k = $m < $n ?? $m !! $n;
        my $work = clone-carray($A, $m * $n);
        my $taus = CArray[num64].allocate($k);

        loop (my int $j = 0; $j < $k; $j = $j + 1) {
            my num64 $norm2 = 0e0;
            loop (my int $i = $j; $i < $m; $i = $i + 1) {
                my num64 $v = $work[$j * $m + $i]; $norm2 = $norm2 + $v * $v;
            }
            my num64 $xnorm = sqrt($norm2);
            if $xnorm == 0e0 {
                $taus[$j] = 0e0;
                next;
            }
            my num64 $alpha = $work[$j * $m + $j];
            my num64 $beta  = $alpha >= 0e0 ?? -$xnorm !! $xnorm;
            my num64 $v0    = $alpha - $beta;
            $work[$j * $m + $j] = $beta;

            my num64 $inv-v0 = 1e0 / $v0;
            my num64 $vtail2 = 0e0;
            loop (my int $i2 = $j + 1; $i2 < $m; $i2 = $i2 + 1) {
                my num64 $vi = $work[$j * $m + $i2] * $inv-v0;
                $work[$j * $m + $i2] = $vi;
                $vtail2 = $vtail2 + $vi * $vi;
            }
            my num64 $tau = 2e0 / (1e0 + $vtail2);
            $taus[$j] = $tau;

            loop (my int $c = $j + 1; $c < $n; $c = $c + 1) {
                my num64 $dot = $work[$c * $m + $j];
                loop (my int $r = $j + 1; $r < $m; $r = $r + 1) {
                    $dot = $dot + $work[$j * $m + $r] * $work[$c * $m + $r];
                }
                my num64 $scale = $tau * $dot;
                $work[$c * $m + $j] = $work[$c * $m + $j] - $scale;
                loop (my int $r2 = $j + 1; $r2 < $m; $r2 = $r2 + 1) {
                    $work[$c * $m + $r2] = $work[$c * $m + $r2] - $scale * $work[$j * $m + $r2];
                }
            }
        }

        loop (my int $c = 0; $c < $n; $c = $c + 1) {
            my int $max-r = $c < $k ?? $c + 1 !! $k;
            loop (my int $r = 0; $r < $max-r; $r = $r + 1) {
                $R[$c * $k + $r] = $work[$c * $m + $r];
            }
        }

        loop (my int $c2 = 0; $c2 < $k; $c2 = $c2 + 1) {
            $Q[$c2 * $m + $c2] = 1e0;
        }
        loop (my int $j2 = $k - 1; $j2 >= 0; $j2 = $j2 - 1) {
            my num64 $tau = $taus[$j2];
            next if $tau == 0e0;
            loop (my int $c3 = $j2; $c3 < $k; $c3 = $c3 + 1) {
                my num64 $dot = $Q[$c3 * $m + $j2];
                loop (my int $r3 = $j2 + 1; $r3 < $m; $r3 = $r3 + 1) {
                    $dot = $dot + $work[$j2 * $m + $r3] * $Q[$c3 * $m + $r3];
                }
                my num64 $scale = $tau * $dot;
                $Q[$c3 * $m + $j2] = $Q[$c3 * $m + $j2] - $scale;
                loop (my int $r4 = $j2 + 1; $r4 < $m; $r4 = $r4 + 1) {
                    $Q[$c3 * $m + $r4] = $Q[$c3 * $m + $r4] - $scale * $work[$j2 * $m + $r4];
                }
            }
        }
        0
    }

    method eigh(int $n, CArray[num64] $A, CArray[num64] $W, CArray[num64] $V --> int) {
        my $D = CArray[num64].allocate($n * $n);
        loop (my int $j = 0; $j < $n; $j = $j + 1) {
            $D[$j * $n + $j] = $A[$j * $n + $j];
            $V[$j * $n + $j] = 1e0;
            loop (my int $i = $j + 1; $i < $n; $i = $i + 1) {
                my num64 $lij = $A[$j * $n + $i];
                $D[$j * $n + $i] = $lij;
                $D[$i * $n + $j] = $lij;
                $V[$j * $n + $i] = 0e0;
                $V[$i * $n + $j] = 0e0;
            }
        }

        my num64 $tol = $*TOLERANCE.Num;
        for ^64 {
            my num64 $off = 0e0;
            loop (my int $p = 0; $p < $n - 1; $p = $p + 1) {
                loop (my int $q = $p + 1; $q < $n; $q = $q + 1) {
                    my num64 $apq = $D[$q * $n + $p]; $off = $off + $apq * $apq;
                }
            }
            last if sqrt($off) <= $tol * 10e0;

            loop (my int $p2 = 0; $p2 < $n - 1; $p2 = $p2 + 1) {
                loop (my int $q2 = $p2 + 1; $q2 < $n; $q2 = $q2 + 1) {
                    my num64 $apq = $D[$q2 * $n + $p2];
                    next if abs($apq) <= $tol;
                    my num64 $app = $D[$p2 * $n + $p2];
                    my num64 $aqq = $D[$q2 * $n + $q2];
                    my num64 $tau = ($aqq - $app) / (2e0 * $apq);
                    my num64 $t = $tau >= 0e0
                        ??  1e0 / ($tau + sqrt(1e0 + $tau * $tau))
                        !! -1e0 / (-$tau + sqrt(1e0 + $tau * $tau));
                    my num64 $c = 1e0 / sqrt(1e0 + $t * $t);
                    my num64 $s = $t * $c;

                    $D[$p2 * $n + $p2] = $app - $t * $apq;
                    $D[$q2 * $n + $q2] = $aqq + $t * $apq;
                    $D[$q2 * $n + $p2] = 0e0;
                    $D[$p2 * $n + $q2] = 0e0;

                    loop (my int $r = 0; $r < $n; $r = $r + 1) {
                        if $r != $p2 && $r != $q2 {
                            my num64 $drp = $D[$p2 * $n + $r];
                            my num64 $drq = $D[$q2 * $n + $r];
                            my num64 $np = $c * $drp - $s * $drq;
                            my num64 $nq = $s * $drp + $c * $drq;
                            $D[$p2 * $n + $r] = $np; $D[$r * $n + $p2] = $np;
                            $D[$q2 * $n + $r] = $nq; $D[$r * $n + $q2] = $nq;
                        }
                        my num64 $vrp = $V[$p2 * $n + $r];
                        my num64 $vrq = $V[$q2 * $n + $r];
                        $V[$p2 * $n + $r] = $c * $vrp - $s * $vrq;
                        $V[$q2 * $n + $r] = $s * $vrp + $c * $vrq;
                    }
                }
            }
        }

        loop (my int $i = 0; $i < $n; $i = $i + 1) {
            $W[$i] = $D[$i * $n + $i];
        }
        loop (my int $ii = 0; $ii < $n - 1; $ii = $ii + 1) {
            my int $min-idx = $ii;
            loop (my int $j = $ii + 1; $j < $n; $j = $j + 1) {
                $min-idx = $j if $W[$j] < $W[$min-idx];
            }
            if $min-idx != $ii {
                my num64 $tw = $W[$ii]; $W[$ii] = $W[$min-idx]; $W[$min-idx] = $tw;
                loop (my int $r = 0; $r < $n; $r = $r + 1) {
                    my int $p1 = $ii * $n + $r;
                    my int $p2 = $min-idx * $n + $r;
                    my num64 $tv = $V[$p1]; $V[$p1] = $V[$p2]; $V[$p2] = $tv;
                }
            }
        }
        0
    }

    method !svd-tall(int $m, int $n, CArray[num64] $A, CArray[num64] $U, CArray[num64] $S, CArray[num64] $Vt) {
        my $B = clone-carray($A, $m * $n);
        my $V = CArray[num64].allocate($n * $n);
        loop (my int $j = 0; $j < $n; $j = $j + 1) {
            $V[$j * $n + $j] = 1e0;
        }

        my num64 $tol = $*TOLERANCE.Num;
        for ^64 {
            my Bool $converged = True;
            loop (my int $p = 0; $p < $n - 1; $p = $p + 1) {
                loop (my int $q = $p + 1; $q < $n; $q = $q + 1) {
                    my num64 ($app, $aqq, $apq) = (0e0, 0e0, 0e0);
                    my int $po = $p * $m;
                    my int $qo = $q * $m;
                    loop (my int $i = 0; $i < $m; $i = $i + 1) {
                        my num64 $bp = $B[$po + $i];
                        my num64 $bq = $B[$qo + $i]; $app = $app + $bp * $bp; $aqq = $aqq + $bq * $bq; $apq = $apq + $bp * $bq;
                    }
                    next if $app == 0e0 || $aqq == 0e0;
                    next if abs($apq) <= $tol * sqrt($app * $aqq);
                    $converged = False;

                    my num64 $tau = ($aqq - $app) / (2e0 * $apq);
                    my num64 $t = $tau >= 0e0
                        ??  1e0 / ($tau + sqrt(1e0 + $tau * $tau))
                        !! -1e0 / (-$tau + sqrt(1e0 + $tau * $tau));
                    my num64 $c = 1e0 / sqrt(1e0 + $t * $t);
                    my num64 $s = $t * $c;

                    loop (my int $i2 = 0; $i2 < $m; $i2 = $i2 + 1) {
                        my num64 $bp = $B[$po + $i2];
                        my num64 $bq = $B[$qo + $i2];
                        $B[$po + $i2] = $c * $bp - $s * $bq;
                        $B[$qo + $i2] = $s * $bp + $c * $bq;
                    }
                    my int $vp = $p * $n;
                    my int $vq = $q * $n;
                    loop (my int $r = 0; $r < $n; $r = $r + 1) {
                        my num64 $vrp = $V[$vp + $r];
                        my num64 $vrq = $V[$vq + $r];
                        $V[$vp + $r] = $c * $vrp - $s * $vrq;
                        $V[$vq + $r] = $s * $vrp + $c * $vrq;
                    }
                }
            }
            last if $converged;
        }

        my @order = (^$n).list;
        my @norms = (^$n).map(-> $j {
            my num64 $acc = 0e0;
            my int $off = $j * $m;
            loop (my int $i = 0; $i < $m; $i = $i + 1) {
                my num64 $v = $B[$off + $i]; $acc = $acc + $v * $v;
            }
            sqrt($acc)
        });
        @order = @order.sort({ @norms[$^b] <=> @norms[$^a] });

        loop (my int $k = 0; $k < $n; $k = $k + 1) {
            my int $src = @order[$k];
            my num64 $sig = @norms[$src];
            $S[$k] = $sig;
            if $sig > 1e-15 {
                my num64 $inv = 1e0 / $sig;
                loop (my int $i = 0; $i < $m; $i = $i + 1) {
                    $U[$k * $m + $i] = $B[$src * $m + $i] * $inv;
                }
            }
            loop (my int $c = 0; $c < $n; $c = $c + 1) {
                $Vt[$c * $n + $k] = $V[$src * $n + $c];
            }
        }
    }

    method svd(int $m, int $n, CArray[num64] $A, CArray[num64] $U, CArray[num64] $S, CArray[num64] $Vt --> int) {
        if $m >= $n { # UNCOVERABLE
            self!svd-tall($m, $n, $A, $U, $S, $Vt);
        }
        else {
            my $At  = CArray[num64].allocate($n * $m);
            my $Ut  = CArray[num64].allocate($n * $m);
            my $Vtt = CArray[num64].allocate($m * $m);
            self.transpose($m, $n, $A, $At);
            self!svd-tall($n, $m, $At, $Ut, $S, $Vtt);
            self.transpose($m, $m, $Vtt, $U);
            self.transpose($n, $m, $Ut, $Vt);
        }
        0
    }

    # --- Pure-Raku Complex double-precision kernels ---

    method zdotc(CArray[num64] $x, CArray[num64] $y, int $n --> Complex:D) {
        my num64 ($re, $im) = (0e0, 0e0);
        loop (my int $i = 0; $i < $n; $i = $i + 1) {
            my int $p = 2 * $i;
            my num64 ($xr, $xi, $yr, $yi) = ($x[$p], $x[$p + 1], $y[$p], $y[$p + 1]);
            $re = $re + ($xr * $yr + $xi * $yi);
            $im = $im + ($xr * $yi - $xi * $yr);
        }
        Complex.new($re, $im)
    }

    method dznrm2(CArray[num64] $x, int $n --> num64) {
        my num64 $acc = 0e0;
        loop (my int $i = 0; $i < 2 * $n; $i = $i + 1) {
            my num64 $v = $x[$i]; $acc = $acc + $v * $v;
        }
        sqrt($acc)
    }

    method zgemv(int $m, int $n, CArray[num64] $A, CArray[num64] $x, CArray[num64] $y) {
        loop (my int $r = 0; $r < 2 * $m; $r = $r + 1) { $y[$r] = 0e0 }
        loop (my int $c = 0; $c < $n; $c = $c + 1) {
            my num64 ($xr, $xi) = ($x[2 * $c], $x[2 * $c + 1]);
            my int $col-off = 2 * $c * $m;
            loop (my int $i = 0; $i < $m; $i = $i + 1) {
                my int $ai = $col-off + 2 * $i;
                my num64 ($ar, $aim) = ($A[$ai], $A[$ai + 1]);
                $y[2 * $i]     = $y[2 * $i]     + ($ar * $xr - $aim * $xi);
                $y[2 * $i + 1] = $y[2 * $i + 1] + ($ar * $xi + $aim * $xr);
            }
        }
    }

    method zgemm(int $m, int $n, int $k, CArray[num64] $A, CArray[num64] $B, CArray[num64] $C) {
        loop (my int $z = 0; $z < 2 * $m * $n; $z = $z + 1) { $C[$z] = 0e0 }
        loop (my int $j = 0; $j < $n; $j = $j + 1) {
            my int $c-off = 2 * $j * $m;
            my int $b-off = 2 * $j * $k;
            loop (my int $p = 0; $p < $k; $p = $p + 1) {
                my num64 ($br, $bi) = ($B[$b-off + 2 * $p], $B[$b-off + 2 * $p + 1]);
                my int $a-off = 2 * $p * $m;
                loop (my int $r = 0; $r < $m; $r = $r + 1) {
                    my num64 ($ar, $ai) = ($A[$a-off + 2 * $r], $A[$a-off + 2 * $r + 1]);
                    $C[$c-off + 2 * $r]     = $C[$c-off + 2 * $r]     + ($ar * $br - $ai * $bi);
                    $C[$c-off + 2 * $r + 1] = $C[$c-off + 2 * $r + 1] + ($ar * $bi + $ai * $br);
                }
            }
        }
    }

    method ztranspose(int $rows, int $cols, CArray[num64] $A, CArray[num64] $out, Bool $conj) {
        loop (my int $j = 0; $j < $cols; $j = $j + 1) {
            loop (my int $i = 0; $i < $rows; $i = $i + 1) {
                my int $src = 2 * ($j * $rows + $i);
                my int $dst = 2 * ($i * $cols + $j);
                $out[$dst]     = $A[$src];
                $out[$dst + 1] = $conj ?? -$A[$src + 1] !! $A[$src + 1];
            }
        }
    }

    method !zlu-solve-raw(int $n, int $nrhs, CArray[num64] $A, CArray[num64] $B --> int) {
        my int $sign = 1;
        my num64 $tol = $*TOLERANCE.Num;
        loop (my int $k = 0; $k < $n; $k = $k + 1) {
            my int $piv = $k;
            my num64 $maxv = 0e0;
            loop (my int $i = $k; $i < $n; $i = $i + 1) {
                my int $idx = 2 * ($k * $n + $i);
                my num64 $v = sqrt($A[$idx] * $A[$idx] + $A[$idx + 1] * $A[$idx + 1]);
                if $v > $maxv { $maxv = $v; $piv = $i; }
            }
            return 0 if $maxv <= $tol;

            if $piv != $k {
                $sign = -$sign;
                loop (my int $j = $k; $j < $n; $j = $j + 1) {
                    my int $p1 = 2 * ($j * $n + $k);
                    my int $p2 = 2 * ($j * $n + $piv);
                    my num64 ($tr, $ti) = ($A[$p1], $A[$p1 + 1]);
                    $A[$p1] = $A[$p2]; $A[$p1 + 1] = $A[$p2 + 1];
                    $A[$p2] = $tr;     $A[$p2 + 1] = $ti;
                }
                loop (my int $jr = 0; $jr < $nrhs; $jr = $jr + 1) {
                    my int $p1 = 2 * ($jr * $n + $k);
                    my int $p2 = 2 * ($jr * $n + $piv);
                    my num64 ($tr, $ti) = ($B[$p1], $B[$p1 + 1]);
                    $B[$p1] = $B[$p2]; $B[$p1 + 1] = $B[$p2 + 1];
                    $B[$p2] = $tr;     $B[$p2 + 1] = $ti;
                }
            }

            my int $dk = 2 * ($k * $n + $k);
            my num64 ($dr, $di) = ($A[$dk], $A[$dk + 1]);
            my num64 $dnorm2 = $dr * $dr + $di * $di;
            loop (my int $r = $k + 1; $r < $n; $r = $r + 1) {
                my int $rk = 2 * ($k * $n + $r);
                my num64 ($ar, $ai) = ($A[$rk], $A[$rk + 1]);
                my num64 $fr = ($ar * $dr + $ai * $di) / $dnorm2;
                my num64 $fi = ($ai * $dr - $ar * $di) / $dnorm2;
                $A[$rk] = $fr; $A[$rk + 1] = $fi;
                loop (my int $j = $k + 1; $j < $n; $j = $j + 1) {
                    my int $rj = 2 * ($j * $n + $r);
                    my int $kj = 2 * ($j * $n + $k);
                    my num64 ($kr, $ki) = ($A[$kj], $A[$kj + 1]);
                    $A[$rj]     = $A[$rj]     - ($fr * $kr - $fi * $ki);
                    $A[$rj + 1] = $A[$rj + 1] - ($fr * $ki + $fi * $kr);
                }
                loop (my int $jr = 0; $jr < $nrhs; $jr = $jr + 1) {
                    my int $rb = 2 * ($jr * $n + $r);
                    my int $kb = 2 * ($jr * $n + $k);
                    my num64 ($br, $bi) = ($B[$kb], $B[$kb + 1]);
                    $B[$rb]     = $B[$rb]     - ($fr * $br - $fi * $bi);
                    $B[$rb + 1] = $B[$rb + 1] - ($fr * $bi + $fi * $br);
                }
            }
        }

        loop (my int $jr = 0; $jr < $nrhs; $jr = $jr + 1) {
            my int $b-off = 2 * $jr * $n;
            loop (my int $i = $n - 1; $i >= 0; $i = $i - 1) {
                my num64 ($sr, $si) = ($B[$b-off + 2 * $i], $B[$b-off + 2 * $i + 1]);
                loop (my int $c = $i + 1; $c < $n; $c = $c + 1) {
                    my int $ci = 2 * ($c * $n + $i);
                    my num64 ($ar, $ai) = ($A[$ci], $A[$ci + 1]);
                    my num64 ($xr, $xi) = ($B[$b-off + 2 * $c], $B[$b-off + 2 * $c + 1]);
                    $sr = $sr - ($ar * $xr - $ai * $xi);
                    $si = $si - ($ar * $xi + $ai * $xr);
                }
                my int $di-idx = 2 * ($i * $n + $i);
                my num64 ($dr, $di) = ($A[$di-idx], $A[$di-idx + 1]);
                my num64 $dn2 = $dr * $dr + $di * $di;
                $B[$b-off + 2 * $i]     = ($sr * $dr + $si * $di) / $dn2;
                $B[$b-off + 2 * $i + 1] = ($si * $dr - $sr * $di) / $dn2;
            }
        }
        $sign
    }

    method zsolve(int $n, int $nrhs, CArray[num64] $A, CArray[num64] $B, CArray[num64] $X --> int) {
        my $work-a = clone-carray($A, 2 * $n * $n);
        loop (my int $i = 0; $i < 2 * $n * $nrhs; $i = $i + 1) { $X[$i] = $B[$i] }
        self!zlu-solve-raw($n, $nrhs, $work-a, $X) == 0 ?? 1 !! 0
    }

    method zinv(int $n, CArray[num64] $A, CArray[num64] $out --> int) {
        my $work-a = clone-carray($A, 2 * $n * $n);
        loop (my int $z = 0; $z < 2 * $n * $n; $z = $z + 1) { $out[$z] = 0e0 }
        loop (my int $j = 0; $j < $n; $j = $j + 1) { $out[2 * ($j * $n + $j)] = 1e0 }
        self!zlu-solve-raw($n, $n, $work-a, $out) == 0 ?? 1 !! 0
    }

    method zdet(int $n, CArray[num64] $A --> Complex:D) {
        my $work-a = clone-carray($A, 2 * $n * $n);
        my $dummy = CArray[num64].allocate(2);
        my int $sig = self!zlu-solve-raw($n, 0, $work-a, $dummy);
        return Complex.new(0e0, 0e0) if $sig == 0;
        my Complex $d = Complex.new($sig.Num, 0e0);
        loop (my int $i = 0; $i < $n; $i = $i + 1) {
            my int $idx = 2 * ($i * $n + $i);
            $d = $d * Complex.new($work-a[$idx], $work-a[$idx + 1]);
        }
        $d
    }

    method zcholesky(int $n, CArray[num64] $A, CArray[num64] $L --> int) {
        my num64 $tol = $*TOLERANCE.Num;
        loop (my int $idx = 0; $idx < 2 * $n * $n; $idx = $idx + 1) { $L[$idx] = $A[$idx] }
        loop (my int $j = 0; $j < $n; $j = $j + 1) {
            my int $jj = 2 * ($j * $n + $j);
            return $j + 1 if abs($L[$jj + 1]) > $tol;
            my num64 $sum = $L[$jj];
            loop (my int $k = 0; $k < $j; $k = $k + 1) {
                my int $jk = 2 * ($k * $n + $j);
                $sum = $sum - ($L[$jk] * $L[$jk] + $L[$jk + 1] * $L[$jk + 1]);
            }
            return $j + 1 if $sum <= 0e0;
            my num64 $diag = sqrt($sum);
            $L[$jj] = $diag; $L[$jj + 1] = 0e0;
            loop (my int $i = $j + 1; $i < $n; $i = $i + 1) {
                my int $ij = 2 * ($j * $n + $i);
                my num64 ($sr, $si) = ($L[$ij], $L[$ij + 1]);
                loop (my int $k = 0; $k < $j; $k = $k + 1) {
                    my int $ik = 2 * ($k * $n + $i);
                    my int $jk = 2 * ($k * $n + $j);
                    my num64 ($ikr, $iki, $jkr, $jki) = ($L[$ik], $L[$ik + 1], $L[$jk], -$L[$jk + 1]);
                    $sr = $sr - ($ikr * $jkr - $iki * $jki);
                    $si = $si - ($ikr * $jki + $iki * $jkr);
                }
                $L[$ij] = $sr / $diag; $L[$ij + 1] = $si / $diag;
                my int $ji = 2 * ($i * $n + $j);
                $L[$ji] = 0e0; $L[$ji + 1] = 0e0;
            }
        }
        0
    }

    method zqr(int $m, int $n, CArray[num64] $A, CArray[num64] $Q, CArray[num64] $R --> int) {
        my int $k = $m < $n ?? $m !! $n;
        my $work = clone-carray($A, 2 * $m * $n);
        my $Uvecs = CArray[num64].allocate(2 * $m * $k);
        my $betas = CArray[num64].allocate($k);

        loop (my int $j = 0; $j < $k; $j = $j + 1) {
            my num64 $nrm2 = 0e0;
            loop (my int $i = $j; $i < $m; $i = $i + 1) {
                my int $idx = 2 * ($j * $m + $i);
                $nrm2 = $nrm2 + $work[$idx] * $work[$idx] + $work[$idx + 1] * $work[$idx + 1];
            }
            my num64 $sigma = sqrt($nrm2);
            if $sigma == 0e0 {
                $betas[$j] = 0e0;
                next;
            }
            my int $jj = 2 * ($j * $m + $j);
            my num64 ($x0r, $x0i) = ($work[$jj], $work[$jj + 1]);
            my num64 $r0 = sqrt($x0r * $x0r + $x0i * $x0i);
            my num64 ($wr, $wi) = $r0 == 0e0 ?? (1e0, 0e0) !! ($x0r / $r0, $x0i / $r0);
            my num64 ($alr, $ali) = (-$wr * $sigma, -$wi * $sigma);
            my num64 $beta = $sigma * ($sigma + $r0);
            $betas[$j] = $beta;

            $Uvecs[2 * ($j * $m + $j)]     = $x0r - $alr;
            $Uvecs[2 * ($j * $m + $j) + 1] = $x0i - $ali;
            loop (my int $i2 = $j + 1; $i2 < $m; $i2 = $i2 + 1) {
                my int $p = 2 * ($j * $m + $i2);
                $Uvecs[$p]     = $work[$p];
                $Uvecs[$p + 1] = $work[$p + 1];
                $work[$p] = 0e0; $work[$p + 1] = 0e0;
            }
            $work[$jj] = $alr; $work[$jj + 1] = $ali;

            loop (my int $c = $j + 1; $c < $n; $c = $c + 1) {
                my num64 ($dr, $di) = (0e0, 0e0);
                loop (my int $r = $j; $r < $m; $r = $r + 1) {
                    my int $up = 2 * ($j * $m + $r);
                    my int $wp = 2 * ($c * $m + $r);
                    my num64 ($ur, $ui, $xr, $xi) = ($Uvecs[$up], $Uvecs[$up + 1], $work[$wp], $work[$wp + 1]);
                    $dr = $dr + ($ur * $xr + $ui * $xi);
                    $di = $di + ($ur * $xi - $ui * $xr);
                }
                $dr = $dr / $beta; $di = $di / $beta;
                loop (my int $r2 = $j; $r2 < $m; $r2 = $r2 + 1) {
                    my int $up = 2 * ($j * $m + $r2);
                    my int $wp = 2 * ($c * $m + $r2);
                    my num64 ($ur, $ui) = ($Uvecs[$up], $Uvecs[$up + 1]);
                    $work[$wp]     = $work[$wp]     - ($ur * $dr - $ui * $di);
                    $work[$wp + 1] = $work[$wp + 1] - ($ur * $di + $ui * $dr);
                }
            }
        }

        loop (my int $z = 0; $z < 2 * $k * $n; $z = $z + 1) { $R[$z] = 0e0 }
        loop (my int $c = 0; $c < $n; $c = $c + 1) {
            my int $max-r = $c < $k ?? $c + 1 !! $k;
            loop (my int $r = 0; $r < $max-r; $r = $r + 1) {
                $R[2 * ($c * $k + $r)]     = $work[2 * ($c * $m + $r)];
                $R[2 * ($c * $k + $r) + 1] = $work[2 * ($c * $m + $r) + 1];
            }
        }

        loop (my int $zq = 0; $zq < 2 * $m * $k; $zq = $zq + 1) { $Q[$zq] = 0e0 }
        loop (my int $c2 = 0; $c2 < $k; $c2 = $c2 + 1) { $Q[2 * ($c2 * $m + $c2)] = 1e0 }
        loop (my int $j2 = $k - 1; $j2 >= 0; $j2 = $j2 - 1) {
            my num64 $beta = $betas[$j2];
            next if $beta == 0e0;
            loop (my int $c3 = $j2; $c3 < $k; $c3 = $c3 + 1) {
                my num64 ($dr, $di) = (0e0, 0e0);
                loop (my int $r3 = $j2; $r3 < $m; $r3 = $r3 + 1) {
                    my int $up = 2 * ($j2 * $m + $r3);
                    my int $qp = 2 * ($c3 * $m + $r3);
                    my num64 ($ur, $ui, $qr, $qi) = ($Uvecs[$up], $Uvecs[$up + 1], $Q[$qp], $Q[$qp + 1]);
                    $dr = $dr + ($ur * $qr + $ui * $qi);
                    $di = $di + ($ur * $qi - $ui * $qr);
                }
                $dr = $dr / $beta; $di = $di / $beta;
                loop (my int $r4 = $j2; $r4 < $m; $r4 = $r4 + 1) {
                    my int $up = 2 * ($j2 * $m + $r4);
                    my int $qp = 2 * ($c3 * $m + $r4);
                    my num64 ($ur, $ui) = ($Uvecs[$up], $Uvecs[$up + 1]);
                    $Q[$qp]     = $Q[$qp]     - ($ur * $dr - $ui * $di);
                    $Q[$qp + 1] = $Q[$qp + 1] - ($ur * $di + $ui * $dr);
                }
            }
        }
        0
    }

    method zeigh(int $n, CArray[num64] $A, CArray[num64] $W, CArray[num64] $V --> int) {
        my $D = CArray[num64].allocate(2 * $n * $n);
        loop (my int $zv = 0; $zv < 2 * $n * $n; $zv = $zv + 1) { $V[$zv] = 0e0 }
        loop (my int $j = 0; $j < $n; $j = $j + 1) {
            $D[2 * ($j * $n + $j)] = $A[2 * ($j * $n + $j)];
            $V[2 * ($j * $n + $j)] = 1e0;
            loop (my int $i = $j + 1; $i < $n; $i = $i + 1) {
                my int $ij = 2 * ($j * $n + $i);
                my int $ji = 2 * ($i * $n + $j);
                $D[$ij] = $A[$ij]; $D[$ij + 1] =  $A[$ij + 1];
                $D[$ji] = $A[$ij]; $D[$ji + 1] = -$A[$ij + 1];
            }
        }

        my num64 $tol = $*TOLERANCE.Num;
        for ^64 {
            my num64 $off = 0e0;
            loop (my int $p = 0; $p < $n - 1; $p = $p + 1) {
                loop (my int $q = $p + 1; $q < $n; $q = $q + 1) {
                    my int $qp = 2 * ($p * $n + $q);
                    $off = $off + $D[$qp] * $D[$qp] + $D[$qp + 1] * $D[$qp + 1];
                }
            }
            last if sqrt($off) <= $tol * 10e0;

            loop (my int $p2 = 0; $p2 < $n - 1; $p2 = $p2 + 1) {
                loop (my int $q2 = $p2 + 1; $q2 < $n; $q2 = $q2 + 1) {
                    my int $qp = 2 * ($p2 * $n + $q2); # D[q2, p2]
                    my num64 ($gr, $gi) = ($D[$qp], $D[$qp + 1]);
                    my num64 $apq = sqrt($gr * $gr + $gi * $gi);
                    next if $apq <= $tol;

                    # Phase-align column/row q2 by omega = D[q2, p2] / |D[q2, p2]| so D[q2, p2] becomes real positive $apq
                    my num64 ($wr, $wi) = ($gr / $apq, $gi / $apq);
                    loop (my int $r0 = 0; $r0 < $n; $r0 = $r0 + 1) {
                        my int $rq = 2 * ($q2 * $n + $r0);
                        my num64 ($dr, $di) = ($D[$rq], $D[$rq + 1]);
                        $D[$rq]     = $dr * $wr - $di * $wi;
                        $D[$rq + 1] = $dr * $wi + $di * $wr;

                        my int $vq = 2 * ($q2 * $n + $r0);
                        my num64 ($vr, $vi) = ($V[$vq], $V[$vq + 1]);
                        $V[$vq]     = $vr * $wr - $vi * $wi;
                        $V[$vq + 1] = $vr * $wi + $vi * $wr;
                    }
                    loop (my int $c0 = 0; $c0 < $n; $c0 = $c0 + 1) {
                        my int $qc = 2 * ($c0 * $n + $q2);
                        my num64 ($dr, $di) = ($D[$qc], $D[$qc + 1]);
                        $D[$qc]     = $dr * $wr + $di * $wi;
                        $D[$qc + 1] = $di * $wr - $dr * $wi;
                    }

                    my num64 $app = $D[2 * ($p2 * $n + $p2)];
                    my num64 $aqq = $D[2 * ($q2 * $n + $q2)];
                    my num64 $tau = ($aqq - $app) / (2e0 * $apq);
                    my num64 $t = $tau >= 0e0
                        ??  1e0 / ($tau + sqrt(1e0 + $tau * $tau))
                        !! -1e0 / (-$tau + sqrt(1e0 + $tau * $tau));
                    my num64 $c = 1e0 / sqrt(1e0 + $t * $t);
                    my num64 $s = $t * $c;

                    $D[2 * ($p2 * $n + $p2)] = $app - $t * $apq;
                    $D[2 * ($p2 * $n + $p2) + 1] = 0e0;
                    $D[2 * ($q2 * $n + $q2)] = $aqq + $t * $apq;
                    $D[2 * ($q2 * $n + $q2) + 1] = 0e0;
                    $D[2 * ($p2 * $n + $q2)] = 0e0; $D[2 * ($p2 * $n + $q2) + 1] = 0e0;
                    $D[2 * ($q2 * $n + $p2)] = 0e0; $D[2 * ($q2 * $n + $p2) + 1] = 0e0;

                    loop (my int $r = 0; $r < $n; $r = $r + 1) {
                        if $r != $p2 && $r != $q2 {
                            my int $rp = 2 * ($p2 * $n + $r);
                            my int $rq = 2 * ($q2 * $n + $r);
                            my num64 ($pr, $pi, $qr, $qi) = ($D[$rp], $D[$rp + 1], $D[$rq], $D[$rq + 1]);
                            my num64 ($npr, $npi) = ($c * $pr - $s * $qr, $c * $pi - $s * $qi);
                            my num64 ($nqr, $nqi) = ($s * $pr + $c * $qr, $s * $pi + $c * $qi);
                            $D[$rp] = $npr; $D[$rp + 1] = $npi;
                            $D[2 * ($r * $n + $p2)] = $npr; $D[2 * ($r * $n + $p2) + 1] = -$npi;
                            $D[$rq] = $nqr; $D[$rq + 1] = $nqi;
                            $D[2 * ($r * $n + $q2)] = $nqr; $D[2 * ($r * $n + $q2) + 1] = -$nqi;
                        }
                        my int $vp = 2 * ($p2 * $n + $r);
                        my int $vq = 2 * ($q2 * $n + $r);
                        my num64 ($vpr, $vpi, $vqr, $vqi) = ($V[$vp], $V[$vp + 1], $V[$vq], $V[$vq + 1]);
                        $V[$vp] = $c * $vpr - $s * $vqr; $V[$vp + 1] = $c * $vpi - $s * $vqi;
                        $V[$vq] = $s * $vpr + $c * $vqr; $V[$vq + 1] = $s * $vpi + $c * $vqi;
                    }
                }
            }
        }

        loop (my int $i = 0; $i < $n; $i = $i + 1) {
            $W[$i] = $D[2 * ($i * $n + $i)];
        }
        loop (my int $ii = 0; $ii < $n - 1; $ii = $ii + 1) {
            my int $min-idx = $ii;
            loop (my int $j = $ii + 1; $j < $n; $j = $j + 1) {
                $min-idx = $j if $W[$j] < $W[$min-idx];
            }
            if $min-idx != $ii {
                my num64 $tw = $W[$ii]; $W[$ii] = $W[$min-idx]; $W[$min-idx] = $tw;
                loop (my int $r = 0; $r < $n; $r = $r + 1) {
                    my int $p1 = 2 * ($ii * $n + $r);
                    my int $p2 = 2 * ($min-idx * $n + $r);
                    my num64 ($tr, $ti) = ($V[$p1], $V[$p1 + 1]);
                    $V[$p1] = $V[$p2]; $V[$p1 + 1] = $V[$p2 + 1];
                    $V[$p2] = $tr;     $V[$p2 + 1] = $ti;
                }
            }
        }
        0
    }

    method !zsvd-tall(int $m, int $n, CArray[num64] $A, CArray[num64] $U, CArray[num64] $S, CArray[num64] $Vt) {
        my $B = clone-carray($A, 2 * $m * $n);
        my $V = CArray[num64].allocate(2 * $n * $n);
        loop (my int $j = 0; $j < $n; $j = $j + 1) { $V[2 * ($j * $n + $j)] = 1e0 }

        my num64 $tol = $*TOLERANCE.Num;
        for ^64 {
            my Bool $converged = True;
            loop (my int $p = 0; $p < $n - 1; $p = $p + 1) {
                loop (my int $q = $p + 1; $q < $n; $q = $q + 1) {
                    my num64 ($app, $aqq, $gr, $gi) = (0e0, 0e0, 0e0, 0e0);
                    my int $po = 2 * $p * $m;
                    my int $qo = 2 * $q * $m;
                    loop (my int $i = 0; $i < $m; $i = $i + 1) {
                        my num64 ($pr, $pi) = ($B[$po + 2 * $i], $B[$po + 2 * $i + 1]);
                        my num64 ($qr, $qi) = ($B[$qo + 2 * $i], $B[$qo + 2 * $i + 1]);
                        $app = $app + ($pr * $pr + $pi * $pi);
                        $aqq = $aqq + ($qr * $qr + $qi * $qi);
                        $gr  = $gr  + ($pr * $qr + $pi * $qi);
                        $gi  = $gi  + ($pr * $qi - $pi * $qr);
                    }
                    next if $app == 0e0 || $aqq == 0e0;
                    my num64 $apq = sqrt($gr * $gr + $gi * $gi);
                    next if $apq <= $tol * sqrt($app * $aqq);
                    $converged = False;

                    my num64 ($wr, $wi) = ($gr / $apq, -$gi / $apq); # conj(g)/|g|
                    my num64 $tau = ($aqq - $app) / (2e0 * $apq);
                    my num64 $t = $tau >= 0e0
                        ??  1e0 / ($tau + sqrt(1e0 + $tau * $tau))
                        !! -1e0 / (-$tau + sqrt(1e0 + $tau * $tau));
                    my num64 $c = 1e0 / sqrt(1e0 + $t * $t);
                    my num64 $s = $t * $c;

                    loop (my int $i2 = 0; $i2 < $m; $i2 = $i2 + 1) {
                        my num64 ($pr, $pi) = ($B[$po + 2 * $i2], $B[$po + 2 * $i2 + 1]);
                        my num64 ($qr0, $qi0) = ($B[$qo + 2 * $i2], $B[$qo + 2 * $i2 + 1]);
                        my num64 ($qr, $qi) = ($qr0 * $wr - $qi0 * $wi, $qr0 * $wi + $qi0 * $wr);
                        $B[$po + 2 * $i2]     = $c * $pr - $s * $qr;
                        $B[$po + 2 * $i2 + 1] = $c * $pi - $s * $qi;
                        $B[$qo + 2 * $i2]     = $s * $pr + $c * $qr;
                        $B[$qo + 2 * $i2 + 1] = $s * $pi + $c * $qi;
                    }
                    my int $vp = 2 * $p * $n;
                    my int $vq = 2 * $q * $n;
                    loop (my int $r = 0; $r < $n; $r = $r + 1) {
                        my num64 ($vpr, $vpi) = ($V[$vp + 2 * $r], $V[$vp + 2 * $r + 1]);
                        my num64 ($vqr0, $vqi0) = ($V[$vq + 2 * $r], $V[$vq + 2 * $r + 1]);
                        my num64 ($vqr, $vqi) = ($vqr0 * $wr - $vqi0 * $wi, $vqr0 * $wi + $vqi0 * $wr);
                        $V[$vp + 2 * $r]     = $c * $vpr - $s * $vqr;
                        $V[$vp + 2 * $r + 1] = $c * $vpi - $s * $vqi;
                        $V[$vq + 2 * $r]     = $s * $vpr + $c * $vqr;
                        $V[$vq + 2 * $r + 1] = $s * $vpi + $c * $vqi;
                    }
                }
            }
            last if $converged;
        }

        my @norms = (^$n).map(-> $j {
            my num64 $acc = 0e0;
            my int $off = 2 * $j * $m;
            loop (my int $i = 0; $i < 2 * $m; $i = $i + 1) {
                my num64 $v = $B[$off + $i]; $acc = $acc + $v * $v;
            }
            sqrt($acc)
        });
        my @order = (^$n).list.sort({ @norms[$^b] <=> @norms[$^a] });

        loop (my int $zu = 0; $zu < 2 * $m * $n; $zu = $zu + 1) { $U[$zu] = 0e0 }
        loop (my int $k = 0; $k < $n; $k = $k + 1) {
            my int $src = @order[$k];
            my num64 $sig = @norms[$src];
            $S[$k] = $sig;
            if $sig > 1e-15 {
                my num64 $inv = 1e0 / $sig;
                loop (my int $i = 0; $i < 2 * $m; $i = $i + 1) {
                    $U[2 * $k * $m + $i] = $B[2 * $src * $m + $i] * $inv;
                }
            }
            loop (my int $c = 0; $c < $n; $c = $c + 1) {
                $Vt[2 * ($c * $n + $k)]     =  $V[2 * ($src * $n + $c)];
                $Vt[2 * ($c * $n + $k) + 1] = -$V[2 * ($src * $n + $c) + 1];
            }
        }
    }

    method zsvd(int $m, int $n, CArray[num64] $A, CArray[num64] $U, CArray[num64] $S, CArray[num64] $Vt --> int) {
        if $m >= $n { # UNCOVERABLE
            self!zsvd-tall($m, $n, $A, $U, $S, $Vt);
        }
        else {
            my $Ah  = CArray[num64].allocate(2 * $n * $m);
            my $Ut  = CArray[num64].allocate(2 * $n * $m);
            my $Vtt = CArray[num64].allocate(2 * $m * $m);
            self.ztranspose($m, $n, $A, $Ah, True);
            self!zsvd-tall($n, $m, $Ah, $Ut, $S, $Vtt);
            self.ztranspose($m, $m, $Vtt, $U, True);
            self.ztranspose($n, $m, $Ut, $Vt, True);
        }
        0
    }
}

# --- Portable NativeCall library discovery & BLAS/LAPACK backends ---

my constant @OPENBLAS-CANDIDATES = (
    'libopenblas.so.0', 'libopenblas.so',
    'libopenblas.dylib',
    '/opt/homebrew/opt/openblas/lib/libopenblas.dylib',
    '/usr/local/opt/openblas/lib/libopenblas.dylib',
    '/System/Library/Frameworks/Accelerate.framework/Accelerate',
    'libopenblas.dll', 'openblas',
);

my constant @REFBLAS-CANDIDATES = (
    'libblas.so.3', 'libblas.so',
    'libblas.dylib',
    '/System/Library/Frameworks/Accelerate.framework/Accelerate',
    'libblas.dll', 'blas',
);

my constant @LAPACK-CANDIDATES = (
    'liblapack.so.3', 'liblapack.so',
    'libopenblas.so.0', 'libopenblas.so',
    'liblapack.dylib', 'libopenblas.dylib',
    '/opt/homebrew/opt/openblas/lib/libopenblas.dylib',
    '/usr/local/opt/openblas/lib/libopenblas.dylib',
    '/System/Library/Frameworks/Accelerate.framework/Accelerate',
    'liblapack.dll', 'lapack',
);

sub find-native-lib(Str:D $env-key, Str:D $symbol, @candidates --> Str) {
    with %*ENV{$env-key} -> $override {
        if $override.chars > 0 {
            return $override if so (try cglobal($override, $symbol, Pointer));
            return Str;
        }
    }
    for @candidates -> $cand {
        return $cand if so (try cglobal($cand, $symbol, Pointer));
    }
    Str
}

sub openblas-lib(--> Str) { find-native-lib('RAKU_OPENBLAS_LIB', 'cblas_ddot', @OPENBLAS-CANDIDATES) // 'openblas' }
sub refblas-lib(--> Str)  { find-native-lib('RAKU_BLAS_LIB',     'ddot_',      @REFBLAS-CANDIDATES)  // 'blas'     }
sub lapack-lib(--> Str)   { find-native-lib('RAKU_LAPACK_LIB',   'dgetrf_',    @LAPACK-CANDIDATES)   // 'lapack'   }

constant CblasColMajor = 102;
constant CblasNoTrans  = 111;

# OpenBLAS real & complex CBLAS symbols
sub cblas_ddot(int32, CArray[num64], int32, CArray[num64], int32 --> num64) is native(&openblas-lib) {*} # UNCOVERABLE
sub cblas_dnrm2(int32, CArray[num64], int32 --> num64) is native(&openblas-lib) {*} # UNCOVERABLE
sub cblas_dgemv(int32, int32, int32, int32, num64, CArray[num64], int32, CArray[num64], int32, num64, CArray[num64], int32) is native(&openblas-lib) {*} # UNCOVERABLE
sub cblas_dgemm(int32, int32, int32, int32, int32, int32, num64, CArray[num64], int32, CArray[num64], int32, num64, CArray[num64], int32) is native(&openblas-lib) {*} # UNCOVERABLE
sub cblas_zdotc_sub(int32, CArray[num64], int32, CArray[num64], int32, CArray[num64]) is native(&openblas-lib) {*} # UNCOVERABLE
sub cblas_dznrm2(int32, CArray[num64], int32 --> num64) is native(&openblas-lib) {*} # UNCOVERABLE
sub cblas_zgemv(int32, int32, int32, int32, CArray[num64], CArray[num64], int32, CArray[num64], int32, CArray[num64], CArray[num64], int32) is native(&openblas-lib) {*} # UNCOVERABLE
sub cblas_zgemm(int32, int32, int32, int32, int32, int32, CArray[num64], CArray[num64], int32, CArray[num64], int32, CArray[num64], CArray[num64], int32) is native(&openblas-lib) {*} # UNCOVERABLE

# Reference BLAS real & complex symbols
sub ddot_(int32 is rw, CArray[num64], int32 is rw, CArray[num64], int32 is rw --> num64) is native(&refblas-lib) {*} # UNCOVERABLE
sub dnrm2_(int32 is rw, CArray[num64], int32 is rw --> num64) is native(&refblas-lib) {*} # UNCOVERABLE
sub dgemv_(Str, int32 is rw, int32 is rw, num64 is rw, CArray[num64], int32 is rw, CArray[num64], int32 is rw, num64 is rw, CArray[num64], int32 is rw) is native(&refblas-lib) {*} # UNCOVERABLE
sub dgemm_(Str, Str, int32 is rw, int32 is rw, int32 is rw, num64 is rw, CArray[num64], int32 is rw, CArray[num64], int32 is rw, num64 is rw, CArray[num64], int32 is rw) is native(&refblas-lib) {*} # UNCOVERABLE
sub dznrm2_(int32 is rw, CArray[num64], int32 is rw --> num64) is native(&refblas-lib) {*} # UNCOVERABLE
sub zgemv_(Str, int32 is rw, int32 is rw, CArray[num64], CArray[num64], int32 is rw, CArray[num64], int32 is rw, CArray[num64], CArray[num64], int32 is rw) is native(&refblas-lib) {*} # UNCOVERABLE
sub zgemm_(Str, Str, int32 is rw, int32 is rw, int32 is rw, CArray[num64], CArray[num64], int32 is rw, CArray[num64], int32 is rw, CArray[num64], CArray[num64], int32 is rw) is native(&refblas-lib) {*} # UNCOVERABLE

# LAPACK real (d*) & complex (z*) symbols
sub dgesv_(int32 is rw, int32 is rw, CArray[num64], int32 is rw, CArray[int32], CArray[num64], int32 is rw, int32 is rw) is native(&lapack-lib) {*} # UNCOVERABLE
sub dgetrf_(int32 is rw, int32 is rw, CArray[num64], int32 is rw, CArray[int32], int32 is rw) is native(&lapack-lib) {*} # UNCOVERABLE
sub dgetri_(int32 is rw, CArray[num64], int32 is rw, CArray[int32], CArray[num64], int32 is rw, int32 is rw) is native(&lapack-lib) {*} # UNCOVERABLE
sub dpotrf_(Str, int32 is rw, CArray[num64], int32 is rw, int32 is rw) is native(&lapack-lib) {*} # UNCOVERABLE
sub dgeqrf_(int32 is rw, int32 is rw, CArray[num64], int32 is rw, CArray[num64], CArray[num64], int32 is rw, int32 is rw) is native(&lapack-lib) {*} # UNCOVERABLE
sub dorgqr_(int32 is rw, int32 is rw, int32 is rw, CArray[num64], int32 is rw, CArray[num64], CArray[num64], int32 is rw, int32 is rw) is native(&lapack-lib) {*} # UNCOVERABLE
sub dgesvd_(Str, Str, int32 is rw, int32 is rw, CArray[num64], int32 is rw, CArray[num64], CArray[num64], int32 is rw, CArray[num64], int32 is rw, CArray[num64], int32 is rw, int32 is rw) is native(&lapack-lib) {*} # UNCOVERABLE
sub dsyev_(Str, Str, int32 is rw, CArray[num64], int32 is rw, CArray[num64], CArray[num64], int32 is rw, int32 is rw) is native(&lapack-lib) {*} # UNCOVERABLE

sub zgesv_(int32 is rw, int32 is rw, CArray[num64], int32 is rw, CArray[int32], CArray[num64], int32 is rw, int32 is rw) is native(&lapack-lib) {*} # UNCOVERABLE
sub zgetrf_(int32 is rw, int32 is rw, CArray[num64], int32 is rw, CArray[int32], int32 is rw) is native(&lapack-lib) {*} # UNCOVERABLE
sub zgetri_(int32 is rw, CArray[num64], int32 is rw, CArray[int32], CArray[num64], int32 is rw, int32 is rw) is native(&lapack-lib) {*} # UNCOVERABLE
sub zpotrf_(Str, int32 is rw, CArray[num64], int32 is rw, int32 is rw) is native(&lapack-lib) {*} # UNCOVERABLE
sub zgeqrf_(int32 is rw, int32 is rw, CArray[num64], int32 is rw, CArray[num64], CArray[num64], int32 is rw, int32 is rw) is native(&lapack-lib) {*} # UNCOVERABLE
sub zungqr_(int32 is rw, int32 is rw, int32 is rw, CArray[num64], int32 is rw, CArray[num64], CArray[num64], int32 is rw, int32 is rw) is native(&lapack-lib) {*} # UNCOVERABLE
sub zgesdd_(Str, int32 is rw, int32 is rw, CArray[num64], int32 is rw, CArray[num64], CArray[num64], int32 is rw, CArray[num64], int32 is rw, CArray[num64], int32 is rw, CArray[num64], CArray[int32], int32 is rw) is native(&lapack-lib) {*} # UNCOVERABLE
sub zheev_(Str, Str, int32 is rw, CArray[num64], int32 is rw, CArray[num64], CArray[num64], int32 is rw, CArray[num64], int32 is rw) is native(&lapack-lib) {*} # UNCOVERABLE

my constant $PURE-FALLBACK = PureRakuBackend.new;

#| Shared LAPACK real & complex decomposition and linear-solve methods.
role LapackOps { # UNCOVERABLE
    method transpose(int $rows, int $cols, CArray[num64] $A, CArray[num64] $out) {
        $PURE-FALLBACK.transpose($rows, $cols, $A, $out);
    }

    method ztranspose(int $rows, int $cols, CArray[num64] $A, CArray[num64] $out, Bool $conj) {
        $PURE-FALLBACK.ztranspose($rows, $cols, $A, $out, $conj);
    }

    method solve-inplace(int $n, int $nrhs, CArray[num64] $A, CArray[num64] $B --> int) {
        my int32 $nn  = to-blas-int32($n, 'solve');
        my int32 $nrh = to-blas-int32($nrhs, 'solve');
        my int32 ($lda, $ldb, $info) = ($nn, $nn, 0);
        my $ipiv = CArray[int32].allocate($n);
        dgesv_($nn, $nrh, $A, $lda, $ipiv, $B, $ldb, $info);
        $info
    }

    method inv-inplace(int $n, CArray[num64] $A --> int) {
        my int32 $nn = to-blas-int32($n, 'inv');
        my int32 ($lda, $info) = ($nn, 0);
        my $ipiv = CArray[int32].allocate($n);
        dgetrf_($nn, $nn, $A, $lda, $ipiv, $info);
        return $info if $info != 0;

        my int32 $lwork = -1;
        my $wquery = CArray[num64].allocate(1);
        dgetri_($nn, $A, $lda, $ipiv, $wquery, $lwork, $info);
        $lwork = $wquery[0].Int max 1;
        my $work = CArray[num64].allocate($lwork);
        dgetri_($nn, $A, $lda, $ipiv, $work, $lwork, $info);
        $info
    }

    method det-inplace(int $n, CArray[num64] $A --> num64) {
        my int32 $nn = to-blas-int32($n, 'det');
        my int32 ($lda, $info) = ($nn, 0);
        my $ipiv = CArray[int32].allocate($n);
        dgetrf_($nn, $nn, $A, $lda, $ipiv, $info);
        return 0e0 if $info > 0;
        my num64 $d = 1e0;
        loop (my int $i = 0; $i < $n; $i = $i + 1) {
            $d = $d * $A[$i * $n + $i];
            $d = -$d if $ipiv[$i] != ($i + 1);
        }
        $d
    }

    method cholesky-inplace(int $n, CArray[num64] $A --> int) {
        my int32 $nn = to-blas-int32($n, 'cholesky');
        my int32 ($lda, $info) = ($nn, 0);
        dpotrf_('L', $nn, $A, $lda, $info);
        return $info if $info != 0;
        loop (my int $j = 1; $j < $n; $j = $j + 1) {
            loop (my int $i = 0; $i < $j; $i = $i + 1) {
                $A[$j * $n + $i] = 0e0;
            }
        }
        0
    }

    method qr(int $m, int $n, CArray[num64] $A, CArray[num64] $Q, CArray[num64] $R --> int) {
        my int $k = $m < $n ?? $m !! $n;
        my int32 $mm = to-blas-int32($m, 'qr');
        my int32 $nn = to-blas-int32($n, 'qr');
        my int32 $kk = to-blas-int32($k, 'qr');
        my $work-a = clone-carray($A, $m * $n);
        my $tau = CArray[num64].allocate($k);
        my int32 ($lda, $lwork, $info) = ($mm, -1, 0);
        my $wq = CArray[num64].allocate(1);
        dgeqrf_($mm, $nn, $work-a, $lda, $tau, $wq, $lwork, $info);
        $lwork = $wq[0].Int max 1;
        my $work = CArray[num64].allocate($lwork);
        dgeqrf_($mm, $nn, $work-a, $lda, $tau, $work, $lwork, $info);
        return $info if $info != 0;

        loop (my int $j = 0; $j < $n; $j = $j + 1) {
            my int $max-r = $j < $k ?? $j + 1 !! $k;
            loop (my int $i = 0; $i < $max-r; $i = $i + 1) {
                $R[$j * $k + $i] = $work-a[$j * $m + $i];
            }
        }

        loop (my int $jc = 0; $jc < $k; $jc = $jc + 1) {
            loop (my int $i = 0; $i < $m; $i = $i + 1) {
                $Q[$jc * $m + $i] = $work-a[$jc * $m + $i];
            }
        }
        $lwork = -1;
        dorgqr_($mm, $kk, $kk, $Q, $lda, $tau, $wq, $lwork, $info);
        $lwork = $wq[0].Int max 1;
        $work = CArray[num64].allocate($lwork);
        dorgqr_($mm, $kk, $kk, $Q, $lda, $tau, $work, $lwork, $info);
        $info
    }

    method svd(int $m, int $n, CArray[num64] $A, CArray[num64] $U, CArray[num64] $S, CArray[num64] $Vt --> int) {
        my int $k = $m < $n ?? $m !! $n;
        my int32 $mm = to-blas-int32($m, 'svd');
        my int32 $nn = to-blas-int32($n, 'svd');
        my int32 $kk = to-blas-int32($k, 'svd');
        my $work-a = clone-carray($A, $m * $n);
        my int32 ($lda, $ldu, $ldvt, $lwork, $info) = ($mm, $mm, $kk, -1, 0);
        my $wq = CArray[num64].allocate(1);
        dgesvd_('S', 'S', $mm, $nn, $work-a, $lda, $S, $U, $ldu, $Vt, $ldvt, $wq, $lwork, $info);
        $lwork = $wq[0].Int max 1;
        my $work = CArray[num64].allocate($lwork);
        dgesvd_('S', 'S', $mm, $nn, $work-a, $lda, $S, $U, $ldu, $Vt, $ldvt, $work, $lwork, $info);
        $info
    }

    method eigh(int $n, CArray[num64] $A, CArray[num64] $W, CArray[num64] $V --> int) {
        my int32 $nn = to-blas-int32($n, 'eigh');
        loop (my int $idx = 0; $idx < $n * $n; $idx = $idx + 1) {
            $V[$idx] = $A[$idx];
        }
        my int32 ($lda, $lwork, $info) = ($nn, -1, 0);
        my $wq = CArray[num64].allocate(1);
        dsyev_('V', 'L', $nn, $V, $lda, $W, $wq, $lwork, $info);
        $lwork = $wq[0].Int max 1;
        my $work = CArray[num64].allocate($lwork);
        dsyev_('V', 'L', $nn, $V, $lda, $W, $work, $lwork, $info);
        $info
    }

    # --- Complex LAPACK operations ---

    method zsolve(int $n, int $nrhs, CArray[num64] $A, CArray[num64] $B, CArray[num64] $X --> int) {
        my int32 $nn  = to-blas-int32($n, 'solve');
        my int32 $nrh = to-blas-int32($nrhs, 'solve');
        my $work-a = clone-carray($A, 2 * $n * $n);
        loop (my int $i = 0; $i < 2 * $n * $nrhs; $i = $i + 1) { $X[$i] = $B[$i] }
        my int32 ($lda, $ldb, $info) = ($nn, $nn, 0);
        my $ipiv = CArray[int32].allocate($n);
        zgesv_($nn, $nrh, $work-a, $lda, $ipiv, $X, $ldb, $info);
        $info
    }

    method zinv(int $n, CArray[num64] $A, CArray[num64] $out --> int) {
        my int32 $nn = to-blas-int32($n, 'inv');
        loop (my int $i = 0; $i < 2 * $n * $n; $i = $i + 1) { $out[$i] = $A[$i] }
        my int32 ($lda, $info) = ($nn, 0);
        my $ipiv = CArray[int32].allocate($n);
        zgetrf_($nn, $nn, $out, $lda, $ipiv, $info);
        return $info if $info != 0;

        my int32 $lwork = -1;
        my $wq = CArray[num64].allocate(2);
        zgetri_($nn, $out, $lda, $ipiv, $wq, $lwork, $info);
        $lwork = $wq[0].Int max 1;
        my $work = CArray[num64].allocate(2 * $lwork);
        zgetri_($nn, $out, $lda, $ipiv, $work, $lwork, $info);
        $info
    }

    method zdet(int $n, CArray[num64] $A --> Complex:D) {
        my int32 $nn = to-blas-int32($n, 'det');
        my $work-a = clone-carray($A, 2 * $n * $n);
        my int32 ($lda, $info) = ($nn, 0);
        my $ipiv = CArray[int32].allocate($n);
        zgetrf_($nn, $nn, $work-a, $lda, $ipiv, $info);
        return Complex.new(0e0, 0e0) if $info > 0;
        my Complex $d = Complex.new(1e0, 0e0);
        loop (my int $i = 0; $i < $n; $i = $i + 1) {
            my int $idx = 2 * ($i * $n + $i);
            $d = $d * Complex.new($work-a[$idx], $work-a[$idx + 1]);
            $d = -$d if $ipiv[$i] != ($i + 1);
        }
        $d
    }

    method zcholesky(int $n, CArray[num64] $A, CArray[num64] $L --> int) {
        my int32 $nn = to-blas-int32($n, 'cholesky');
        my num64 $tol = $*TOLERANCE.Num;
        loop (my int $d = 0; $d < $n; $d = $d + 1) {
            return $d + 1 if abs($A[2 * ($d * $n + $d) + 1]) > $tol;
        }
        loop (my int $i = 0; $i < 2 * $n * $n; $i = $i + 1) { $L[$i] = $A[$i] }
        my int32 ($lda, $info) = ($nn, 0);
        zpotrf_('L', $nn, $L, $lda, $info);
        return $info if $info != 0;
        loop (my int $j = 0; $j < $n; $j = $j + 1) {
            $L[2 * ($j * $n + $j) + 1] = 0e0;
            loop (my int $r = 0; $r < $j; $r = $r + 1) {
                $L[2 * ($j * $n + $r)]     = 0e0;
                $L[2 * ($j * $n + $r) + 1] = 0e0;
            }
        }
        0
    }

    method zqr(int $m, int $n, CArray[num64] $A, CArray[num64] $Q, CArray[num64] $R --> int) {
        my int $k = $m < $n ?? $m !! $n;
        my int32 $mm = to-blas-int32($m, 'qr');
        my int32 $nn = to-blas-int32($n, 'qr');
        my int32 $kk = to-blas-int32($k, 'qr');
        my $work-a = clone-carray($A, 2 * $m * $n);
        my $tau = CArray[num64].allocate(2 * $k);
        my int32 ($lda, $lwork, $info) = ($mm, -1, 0);
        my $wq = CArray[num64].allocate(2);
        zgeqrf_($mm, $nn, $work-a, $lda, $tau, $wq, $lwork, $info);
        $lwork = $wq[0].Int max 1;
        my $work = CArray[num64].allocate(2 * $lwork);
        zgeqrf_($mm, $nn, $work-a, $lda, $tau, $work, $lwork, $info);
        return $info if $info != 0;

        loop (my int $z = 0; $z < 2 * $k * $n; $z = $z + 1) { $R[$z] = 0e0 }
        loop (my int $j = 0; $j < $n; $j = $j + 1) {
            my int $max-r = $j < $k ?? $j + 1 !! $k;
            loop (my int $i = 0; $i < $max-r; $i = $i + 1) {
                $R[2 * ($j * $k + $i)]     = $work-a[2 * ($j * $m + $i)];
                $R[2 * ($j * $k + $i) + 1] = $work-a[2 * ($j * $m + $i) + 1];
            }
        }

        loop (my int $jc = 0; $jc < $k; $jc = $jc + 1) {
            loop (my int $i = 0; $i < 2 * $m; $i = $i + 1) {
                $Q[2 * $jc * $m + $i] = $work-a[2 * $jc * $m + $i];
            }
        }
        $lwork = -1;
        zungqr_($mm, $kk, $kk, $Q, $lda, $tau, $wq, $lwork, $info);
        $lwork = $wq[0].Int max 1;
        $work = CArray[num64].allocate(2 * $lwork);
        zungqr_($mm, $kk, $kk, $Q, $lda, $tau, $work, $lwork, $info);
        $info
    }

    method zsvd(int $m, int $n, CArray[num64] $A, CArray[num64] $U, CArray[num64] $S, CArray[num64] $Vt --> int) {
        my int $k = $m < $n ?? $m !! $n;
        my int $mx = $m > $n ?? $m !! $n;
        my int32 $mm = to-blas-int32($m, 'svd');
        my int32 $nn = to-blas-int32($n, 'svd');
        my int32 $kk = to-blas-int32($k, 'svd');
        my $work-a = clone-carray($A, 2 * $m * $n);
        my int32 ($lda, $ldu, $ldvt, $lwork, $info) = ($mm, $mm, $kk, -1, 0);
        my $wq    = CArray[num64].allocate(2);
        my $rwork = CArray[num64].allocate($k * (5 * $k + 7) max ($k * (2 * $mx + 2 * $k + 1)));
        my $iwork = CArray[int32].allocate(8 * $k);
        zgesdd_('S', $mm, $nn, $work-a, $lda, $S, $U, $ldu, $Vt, $ldvt, $wq, $lwork, $rwork, $iwork, $info);
        $lwork = $wq[0].Int max 1;
        my $work = CArray[num64].allocate(2 * $lwork);
        zgesdd_('S', $mm, $nn, $work-a, $lda, $S, $U, $ldu, $Vt, $ldvt, $work, $lwork, $rwork, $iwork, $info);
        $info
    }

    method zeigh(int $n, CArray[num64] $A, CArray[num64] $W, CArray[num64] $V --> int) {
        my int32 $nn = to-blas-int32($n, 'eigh');
        loop (my int $idx = 0; $idx < 2 * $n * $n; $idx = $idx + 1) {
            $V[$idx] = $A[$idx];
        }
        my int32 ($lda, $lwork, $info) = ($nn, -1, 0);
        my $wq    = CArray[num64].allocate(2);
        my $rwork = CArray[num64].allocate((3 * $n - 2) max 1);
        zheev_('V', 'L', $nn, $V, $lda, $W, $wq, $lwork, $rwork, $info);
        $lwork = $wq[0].Int max 1;
        my $work = CArray[num64].allocate(2 * $lwork);
        zheev_('V', 'L', $nn, $V, $lda, $W, $work, $lwork, $rwork, $info);
        $info
    }
}

#| Preferred hardware-accelerated backend using OpenBLAS (AVX2/FMA SIMD) + LAPACK.
class OpenBlasLapackBackend does Backend does LapackOps is export {
    method name(--> Str:D) { 'openblas-lapack' }

    method dot(CArray[num64] $x, CArray[num64] $y, int $n --> num64) {
        my int32 $nn = to-blas-int32($n, 'dot');
        cblas_ddot($nn, $x, 1, $y, 1)
    }

    method norm2(CArray[num64] $x, int $n --> num64) {
        my int32 $nn = to-blas-int32($n, 'norm');
        cblas_dnrm2($nn, $x, 1)
    }

    method gemv(int $m, int $n, num64 $alpha, CArray[num64] $A, CArray[num64] $x, num64 $beta, CArray[num64] $y) {
        my int32 $mm = to-blas-int32($m, 'gemv');
        my int32 $nn = to-blas-int32($n, 'gemv');
        cblas_dgemv(CblasColMajor, CblasNoTrans, $mm, $nn, $alpha, $A, $mm, $x, 1, $beta, $y, 1);
    }

    method gemm(int $m, int $n, int $k, num64 $alpha, CArray[num64] $A, CArray[num64] $B, num64 $beta, CArray[num64] $C) {
        my int32 $mm = to-blas-int32($m, 'gemm');
        my int32 $nn = to-blas-int32($n, 'gemm');
        my int32 $kk = to-blas-int32($k, 'gemm');
        cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, $mm, $nn, $kk, $alpha, $A, $mm, $B, $kk, $beta, $C, $mm);
    }

    method zdotc(CArray[num64] $x, CArray[num64] $y, int $n --> Complex:D) {
        my int32 $nn = to-blas-int32($n, 'dot');
        my $out = CArray[num64].allocate(2);
        cblas_zdotc_sub($nn, $x, 1, $y, 1, $out);
        Complex.new($out[0], $out[1])
    }

    method dznrm2(CArray[num64] $x, int $n --> num64) {
        my int32 $nn = to-blas-int32($n, 'norm');
        cblas_dznrm2($nn, $x, 1)
    }

    method zgemv(int $m, int $n, CArray[num64] $A, CArray[num64] $x, CArray[num64] $y) {
        my int32 $mm = to-blas-int32($m, 'gemv');
        my int32 $nn = to-blas-int32($n, 'gemv');
        my $one  = CArray[num64].new(1e0, 0e0);
        my $zero = CArray[num64].new(0e0, 0e0);
        cblas_zgemv(CblasColMajor, CblasNoTrans, $mm, $nn, $one, $A, $mm, $x, 1, $zero, $y, 1);
    }

    method zgemm(int $m, int $n, int $k, CArray[num64] $A, CArray[num64] $B, CArray[num64] $C) {
        my int32 $mm = to-blas-int32($m, 'gemm');
        my int32 $nn = to-blas-int32($n, 'gemm');
        my int32 $kk = to-blas-int32($k, 'gemm');
        my $one  = CArray[num64].new(1e0, 0e0);
        my $zero = CArray[num64].new(0e0, 0e0);
        cblas_zgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, $mm, $nn, $kk, $one, $A, $mm, $B, $kk, $zero, $C, $mm);
    }
}

#| Reference Netlib BLAS + LAPACK backend fallback when OpenBLAS is unavailable.
class RefBlasLapackBackend does Backend does LapackOps is export {
    method name(--> Str:D) { 'blas-lapack' }

    method dot(CArray[num64] $x, CArray[num64] $y, int $n --> num64) {
        my int32 $nn = to-blas-int32($n, 'dot');
        my int32 $inc = 1;
        ddot_($nn, $x, $inc, $y, $inc)
    }

    method norm2(CArray[num64] $x, int $n --> num64) {
        my int32 $nn = to-blas-int32($n, 'norm');
        my int32 $inc = 1;
        dnrm2_($nn, $x, $inc)
    }

    method gemv(int $m, int $n, num64 $alpha, CArray[num64] $A, CArray[num64] $x, num64 $beta, CArray[num64] $y) {
        my int32 $mm = to-blas-int32($m, 'gemv');
        my int32 $nn = to-blas-int32($n, 'gemv');
        my int32 ($lda, $inc) = ($mm, 1);
        my num64 ($al, $be) = ($alpha, $beta);
        dgemv_('N', $mm, $nn, $al, $A, $lda, $x, $inc, $be, $y, $inc);
    }

    method gemm(int $m, int $n, int $k, num64 $alpha, CArray[num64] $A, CArray[num64] $B, num64 $beta, CArray[num64] $C) {
        my int32 $mm = to-blas-int32($m, 'gemm');
        my int32 $nn = to-blas-int32($n, 'gemm');
        my int32 $kk = to-blas-int32($k, 'gemm');
        my int32 ($lda, $ldb, $ldc) = ($mm, $kk, $mm);
        my num64 ($al, $be) = ($alpha, $beta);
        dgemm_('N', 'N', $mm, $nn, $kk, $al, $A, $lda, $B, $ldb, $be, $C, $ldc);
    }

    method zdotc(CArray[num64] $x, CArray[num64] $y, int $n --> Complex:D) {
        $PURE-FALLBACK.zdotc($x, $y, $n)
    }

    method dznrm2(CArray[num64] $x, int $n --> num64) {
        my int32 $nn = to-blas-int32($n, 'norm');
        my int32 $inc = 1;
        dznrm2_($nn, $x, $inc)
    }

    method zgemv(int $m, int $n, CArray[num64] $A, CArray[num64] $x, CArray[num64] $y) {
        my int32 $mm = to-blas-int32($m, 'gemv');
        my int32 $nn = to-blas-int32($n, 'gemv');
        my int32 ($lda, $inc) = ($mm, 1);
        my $one  = CArray[num64].new(1e0, 0e0);
        my $zero = CArray[num64].new(0e0, 0e0);
        zgemv_('N', $mm, $nn, $one, $A, $lda, $x, $inc, $zero, $y, $inc);
    }

    method zgemm(int $m, int $n, int $k, CArray[num64] $A, CArray[num64] $B, CArray[num64] $C) {
        my int32 $mm = to-blas-int32($m, 'gemm');
        my int32 $nn = to-blas-int32($n, 'gemm');
        my int32 $kk = to-blas-int32($k, 'gemm');
        my int32 ($lda, $ldb, $ldc) = ($mm, $kk, $mm);
        my $one  = CArray[num64].new(1e0, 0e0);
        my $zero = CArray[num64].new(0e0, 0e0);
        zgemm_('N', 'N', $mm, $nn, $kk, $one, $A, $lda, $B, $ldb, $zero, $C, $ldc);
    }
}

#| True if OpenBLAS shared library is available on this system (honoring RAKU_OPENBLAS_LIB).
sub has-openblas(--> Bool:D) is export { find-native-lib('RAKU_OPENBLAS_LIB', 'cblas_ddot', @OPENBLAS-CANDIDATES).defined }

#| True if reference Netlib BLAS shared library is available on this system (honoring RAKU_BLAS_LIB).
sub has-refblas(--> Bool:D) is export  { find-native-lib('RAKU_BLAS_LIB', 'ddot_', @REFBLAS-CANDIDATES).defined }

#| True if LAPACK shared library is available on this system (honoring RAKU_LAPACK_LIB).
sub has-lapack(--> Bool:D) is export   { find-native-lib('RAKU_LAPACK_LIB', 'dgetrf_', @LAPACK-CANDIDATES).defined }

#| Probe system BLAS/LAPACK availability dynamically (honoring RAKU_LINALG_BACKEND override,
#| otherwise preferring OpenBLAS over reference BLAS, falling back to Pure Raku).
sub detect-backend(--> Backend:D) is export {
    with %*ENV<RAKU_LINALG_BACKEND> -> $req {
        if $req.chars > 0 {
            given $req {
                when 'openblas-lapack' {
                    X::Math::Linalg::InvalidArgument.new(
                        operation => 'detect-backend',
                        reason    => 'RAKU_LINALG_BACKEND=openblas-lapack requested, but OpenBLAS/LAPACK not found',
                    ).throw unless has-lapack() && has-openblas();
                    return OpenBlasLapackBackend.new;
                }
                when 'blas-lapack' {
                    X::Math::Linalg::InvalidArgument.new(
                        operation => 'detect-backend',
                        reason    => 'RAKU_LINALG_BACKEND=blas-lapack requested, but reference BLAS/LAPACK not found',
                    ).throw unless has-lapack() && has-refblas();
                    return RefBlasLapackBackend.new;
                }
                when 'pure-raku' {
                    return PureRakuBackend.new;
                }
                default {
                    X::Math::Linalg::InvalidArgument.new(
                        operation => 'detect-backend',
                        reason    => "Unknown RAKU_LINALG_BACKEND '$req' (expected openblas-lapack, blas-lapack, or pure-raku)",
                    ).throw;
                }
            }
        }
    }
    if has-lapack() {
        return OpenBlasLapackBackend.new if has-openblas();
        return RefBlasLapackBackend.new  if has-refblas();
    }
    PureRakuBackend.new
}

PROCESS::<$LINALG-BACKEND> := my $ = detect-backend()
    unless PROCESS::<$LINALG-BACKEND>:exists;

=begin pod

=head1 AUTHOR

Rafael Alisson Schipiura <rafaelschipiura@gmail.com>

=head1 COPYRIGHT AND LICENSE

Copyright 2026 Rafael Alisson Schipiura

This library is free software; you can redistribute it and/or modify it under the Artistic License 2.0.

=end pod
