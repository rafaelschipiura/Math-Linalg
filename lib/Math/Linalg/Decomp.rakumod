use v6.d;

unit module Math::Linalg::Decomp;

use NativeCall;
use Math::Linalg::Buffer;
use Math::Linalg::Exact;
use Math::Linalg::Exception;
use Math::Linalg::Types;

sub mat-to-rows(TypedMatrix \M) {
    my @s = M.shape;
    my int ($r, $c) = (@s[0].Int, @s[1].Int);
    (^$r).map(-> $i { [(^$c).map(-> $j { M.AT-POS($i, $j) })] }).Array
}

sub wrap-fact-vec(@vals, Mu $b-proto, Mu $m-proto --> TypedVector) {
    if $b-proto ~~ ContiguousVec1D && !(@vals.first(* ~~ Complex).defined) {
        my int $n = @vals.elems;
        my $ca = CArray[num64].allocate($n);
        loop (my int $i = 0; $i < $n; $i = $i + 1) { $ca[$i] = @vals[$i].Num }
        return $b-proto.from-linalg-carray($ca, ($n,));
    }
    pack-typed-vec(@vals, :proto($b-proto ~~ VectorBuffer ?? $b-proto !! Mu), :alg-role(AlgebraicScalar))
}

sub wrap-fact-mat(@rows, int $r, int $c, Mu $b-proto, Mu $m-proto --> TypedMatrix) {
    my $cb-proto = $b-proto ~~ ContiguousMat2D ?? $b-proto !! ($m-proto ~~ ContiguousMat2D ?? $m-proto !! Mu);
    my Bool $has-complex = so @rows.first(-> @rw { @rw.first(* ~~ Complex).defined }).defined;
    if $cb-proto ~~ ContiguousMat2D && !$has-complex {
        my $ca = CArray[num64].allocate($r * $c);
        loop (my int $j = 0; $j < $c; $j = $j + 1) {
            my int $off = $j * $r;
            loop (my int $i = 0; $i < $r; $i = $i + 1) { $ca[$off + $i] = @rows[$i][$j].Num }
        }
        return $cb-proto.from-linalg-carray($ca, ($r, $c));
    }
    my $mb = $b-proto ~~ MatrixBuffer ?? $b-proto !! ($m-proto ~~ MatrixBuffer ?? $m-proto !! Mu);
    pack-typed-mat(@rows, $r, $c, :proto($mb), :alg-role(AlgebraicScalar))
}

#| Reusable LU factorization P * A = L * U supporting Positional destructuring ($P, $L, $U) and O(n^2) .solve.
class LU does Factorization does Positional does Iterable is export {
    has TypedMatrix $.L is required;
    has TypedMatrix $.U is required;
    has Int @.pivots is required;
    has Int:D $.swaps = 0;

    method shape(--> List:D) { $!U.shape }
    method elems(--> Int:D)  { 3 }
    method EXISTS-POS(Int:D $i --> Bool:D) { 0 <= $i <= 2 }

    #| Materialize the permutation matrix P such that P * A = L * U (and A = P^T * L * U).
    method P(--> TypedMatrix) {
        my int $n = @!pivots.elems;
        my @rows = (^$n).map(-> $i {
            my int $col = @!pivots[$i];
            [(^$n).map(-> $j { $j == $col ?? 1 !! 0 })]
        });
        pack-typed-mat(@rows, $n, $n, :force-of(Int))
    }

    method AT-POS(Int:D $i) {
        return self.P if $i == 0;
        return $!L    if $i == 1;
        return $!U    if $i == 2;
        Failure.new(X::OutOfRange.new(:what<index>, :got($i), :range(0..2)))
    }
    method iterator() { (self.P, $!L, $!U).iterator }
    method Capture(--> Capture:D) { \(self.P, $!L, $!U) }

    method det(--> Numeric:D) {
        my int $n = @!pivots.elems;
        my $d = ($!swaps +& 1) ?? -1 !! 1;
        loop (my int $i = 0; $i < $n; $i = $i + 1) {
            my $u = $!U.AT-POS($i, $i);
            return ($u ~~ Num ?? 0e0 !! 0) if is-zero-pivot($u);
            $d = s-mul($d, $u);
        }
        $d
    }

    proto method solve(|) {*}
    multi method solve(VectorInput \b --> TypedVector) {
        my int $n = @!pivots.elems;
        my (@vb, $, $) := extract-exact-vec(b, 'solve');
        if @vb.elems != $n {
            X::Math::Linalg::DimensionMismatch.new(
                operation => 'solve', expected => "length $n", got => "length {@vb.elems}",
            ).throw;
        }
        my @X = lu-solve-columns(mat-to-rows($!L), mat-to-rows($!U), @!pivots, @vb.map({ [$_] }), $n, 1, 'solve');
        wrap-fact-vec(@X.map(*[0]), b, $!U)
    }
    multi method solve(MatrixInput \B --> TypedMatrix) {
        my int $n = @!pivots.elems;
        my (@mb, int $bm, int $nrhs, $, $) := extract-exact-mat(B, 'solve');
        if $bm != $n {
            X::Math::Linalg::DimensionMismatch.new(
                operation => 'solve', expected => "$n rows", got => "$bm rows",
            ).throw;
        }
        my @X = lu-solve-columns(mat-to-rows($!L), mat-to-rows($!U), @!pivots, @mb, $n, $nrhs, 'solve');
        wrap-fact-mat(@X, $n, $nrhs, B, $!U)
    }

    method inv(--> TypedMatrix) {
        my int $n = @!pivots.elems;
        my @I = (^$n).map(-> $i { [(^$n).map(-> $j { $i == $j ?? 1 !! 0 })] });
        my @X = lu-solve-columns(mat-to-rows($!L), mat-to-rows($!U), @!pivots, @I, $n, $n, 'inv');
        wrap-fact-mat(@X, $n, $n, Mu, $!U)
    }
}

#| Reusable Cholesky factorization A = L * L^H acting both as lower-triangular matrix L and O(n^2) Factorization.
class Cholesky does Factorization does Positional does Iterable is export {
    has TypedMatrix $.L is required;

    method shape(--> List:D) { $!L.shape }
    method of(--> Mu)        { $!L.of }
    method elems(--> Int:D)  { $!L.shape[0].Int }
    method EXISTS-POS(Int:D $i --> Bool:D) { 0 <= $i < self.elems }

    #| Conjugate-transpose upper-triangular factor U = L^H.
    method U(--> TypedMatrix) {
        exact-transpose($!L, :conj)
    }

    multi method AT-POS(Int:D $i) {
        my int $c = $!L.shape[1].Int;
        [(^$c).map(-> $j { $!L.AT-POS($i, $j) })]
    }
    multi method AT-POS(Int:D $i, Int:D $j) { $!L.AT-POS($i, $j) }

    method iterator() {
        my ($r, $c) = $!L.shape;
        gather {
            for ^$r -> $i {
                for ^$c -> $j { take $!L.AT-POS($i, $j) }
            }
        }.iterator
    }

    method det(--> Real:D) {
        my int $n = $!L.shape[0].Int;
        my num64 $prod = 1e0;
        loop (my int $i = 0; $i < $n; $i = $i + 1) {
            $prod = $prod * $!L.AT-POS($i, $i).Complex.re;
        }
        ($prod * $prod).Num
    }

    method !solve-cols(@B, int $n, int $nrhs) {
        my @Lrows = mat-to-rows($!L);
        # Forward: L * Y = B
        my @Y = (^$n).map({ [0 xx $nrhs] });
        loop (my int $i = 0; $i < $n; $i = $i + 1) {
            my $lii = @Lrows[$i][$i];
            loop (my int $jr = 0; $jr < $nrhs; $jr = $jr + 1) {
                my $s = @B[$i][$jr];
                loop (my int $k = 0; $k < $i; $k = $k + 1) {
                    $s = $s - @Lrows[$i][$k] * @Y[$k][$jr];
                }
                @Y[$i][$jr] = $s / $lii;
            }
        }
        # Backward: L^H * X = Y
        my @X = (^$n).map({ [0 xx $nrhs] });
        loop (my int $r = $n - 1; $r >= 0; $r = $r - 1) {
            my $lrr = s-conj(@Lrows[$r][$r]);
            loop (my int $jr = 0; $jr < $nrhs; $jr = $jr + 1) {
                my $s = @Y[$r][$jr];
                loop (my int $k = $r + 1; $k < $n; $k = $k + 1) {
                    $s = $s - s-conj(@Lrows[$k][$r]) * @X[$k][$jr];
                }
                @X[$r][$jr] = $s / $lrr;
            }
        }
        @X
    }

    proto method solve(|) {*}
    multi method solve(VectorInput \b --> TypedVector) {
        my int $n = $!L.shape[0].Int;
        my (@vb, $, $) := extract-exact-vec(b, 'solve');
        if @vb.elems != $n {
            X::Math::Linalg::DimensionMismatch.new(
                operation => 'solve', expected => "length $n", got => "length {@vb.elems}",
            ).throw;
        }
        my @X = self!solve-cols(@vb.map({ [$_.Numeric ~~ Complex ?? $_.Complex !! $_.Num] }), $n, 1);
        wrap-fact-vec(@X.map(*[0]), b, $!L)
    }
    multi method solve(MatrixInput \B --> TypedMatrix) {
        my int $n = $!L.shape[0].Int;
        my (@mb, int $bm, int $nrhs, $, $) := extract-exact-mat(B, 'solve');
        if $bm != $n {
            X::Math::Linalg::DimensionMismatch.new(
                operation => 'solve', expected => "$n rows", got => "$bm rows",
            ).throw;
        }
        my @Bnum = @mb.map(-> @rw { [@rw.map({ $_ ~~ Complex ?? $_.Complex !! $_.Num })] });
        my @X = self!solve-cols(@Bnum, $n, $nrhs);
        wrap-fact-mat(@X, $n, $nrhs, B, $!L)
    }

    method inv(--> TypedMatrix) {
        my int $n = $!L.shape[0].Int;
        my @I = (^$n).map(-> $i { [(^$n).map(-> $j { $i == $j ?? 1e0 !! 0e0 })] });
        my @X = self!solve-cols(@I, $n, $n);
        wrap-fact-mat(@X, $n, $n, Mu, $!L)
    }
}

#| Reduced QR factorization A = Q * R supporting Positional/Capture destructuring ($Q, $R) and least-squares .solve.
class QR does Factorization does Positional does Iterable is export {
    has TypedMatrix $.Q is required;
    has TypedMatrix $.R is required;

    method shape(--> List:D) { ($!Q.shape[0], $!R.shape[1]) }
    method elems(--> Int:D)  { 2 }
    method EXISTS-POS(Int:D $i --> Bool:D) { 0 <= $i <= 1 }
    method AT-POS(Int:D $i) {
        return $!Q if $i == 0;
        return $!R if $i == 1;
        Failure.new(X::OutOfRange.new(:what<index>, :got($i), :range(0..1)))
    }
    method iterator() { ($!Q, $!R).iterator }
    method Capture(--> Capture:D) { \($!Q, $!R) }

    method !solve-cols(@B, int $m, int $nrhs) {
        my int $k = $!R.shape[0].Int;
        my int $n = $!R.shape[1].Int;
        X::Math::Linalg::DimensionMismatch.new(operation => 'QR.solve', expected => 'm >= n (tall or square)', got => "($m x $n)").throw
            if $m < $n;
        my @Y;
        loop (my int $i0 = 0; $i0 < $n; $i0 = $i0 + 1) {
            my @ry;
            loop (my int $jr = 0; $jr < $nrhs; $jr = $jr + 1) {
                my $acc = 0e0;
                loop (my int $r = 0; $r < $m; $r = $r + 1) { $acc = $acc + s-conj($!Q.AT-POS($r, $i0)) * @B[$r][$jr] }
                @ry.push($acc);
            }
            @Y.push(@ry);
        }
        # Back-substitute R * X = Y
        my @X = (^$n).map({ [0e0 xx $nrhs] });
        loop (my int $i = $n - 1; $i >= 0; $i = $i - 1) {
            my $rii = $!R.AT-POS($i, $i);
            X::Math::Linalg::Singular.new(operation => 'QR.solve', info => $i + 1).throw
                if $rii.abs <= $*TOLERANCE;
            loop (my int $jr = 0; $jr < $nrhs; $jr = $jr + 1) {
                my $s = @Y[$i][$jr];
                loop (my int $c = $i + 1; $c < $n; $c = $c + 1) {
                    $s = $s - $!R.AT-POS($i, $c) * @X[$c][$jr];
                }
                @X[$i][$jr] = $s / $rii;
            }
        }
        @X
    }

    proto method solve(|) {*}
    multi method solve(VectorInput \b --> TypedVector) {
        my int $m = $!Q.shape[0].Int;
        my (@vb, $, $) := extract-exact-vec(b, 'QR.solve');
        X::Math::Linalg::DimensionMismatch.new(operation => 'QR.solve', expected => "length $m", got => "length {@vb.elems}").throw
            if @vb.elems != $m;
        my @X = self!solve-cols(@vb.map({ [$_ ~~ Complex ?? $_.Complex !! $_.Num] }), $m, 1);
        wrap-fact-vec(@X.map(*[0]), b, $!Q)
    }
    multi method solve(MatrixInput \B --> TypedMatrix) {
        my int $m = $!Q.shape[0].Int;
        my int $n = $!R.shape[1].Int;
        my (@mb, int $bm, int $nrhs, $, $) := extract-exact-mat(B, 'QR.solve');
        X::Math::Linalg::DimensionMismatch.new(operation => 'QR.solve', expected => "$m rows", got => "$bm rows").throw
            if $bm != $m;
        my @Bnum = @mb.map(-> @rw { [@rw.map({ $_ ~~ Complex ?? $_.Complex !! $_.Num })] });
        my @X = self!solve-cols(@Bnum, $m, $nrhs);
        wrap-fact-mat(@X, $n, $nrhs, B, $!Q)
    }
}

#| Thin Singular Value Decomposition A = U * diag(S) * Vt supporting ($U, $S, $Vt) destructuring, .solve, .rank, .cond.
class SVD does Factorization does Positional does Iterable is export {
    has TypedMatrix $.U  is required;
    has TypedVector $.S  is required;
    has TypedMatrix $.Vt is required;

    method shape(--> List:D) { ($!U.shape[0], $!Vt.shape[1]) }
    method elems(--> Int:D)  { 3 }
    method EXISTS-POS(Int:D $i --> Bool:D) { 0 <= $i <= 2 }
    method AT-POS(Int:D $i) {
        return $!U  if $i == 0;
        return $!S  if $i == 1;
        return $!Vt if $i == 2;
        Failure.new(X::OutOfRange.new(:what<index>, :got($i), :range(0..2)))
    }
    method iterator() { ($!U, $!S, $!Vt).iterator }
    method Capture(--> Capture:D) { \($!U, $!S, $!Vt) }

    #| Right singular vectors V = Vt^H.
    method V(--> TypedMatrix) { exact-transpose($!Vt, :conj) }

    #| Numerical rank using threshold max(m, n) * S[0] * $rcond.
    method rank(Real:D :$rcond = $*TOLERANCE --> Int:D) {
        my int $k = $!S.shape[0].Int;
        my num64 $smax = $!S.AT-POS(0).Num;
        return 0 if $smax == 0e0;
        my int $mn = $!U.shape[0].Int max $!Vt.shape[1].Int;
        my num64 $cutoff = $mn * $smax * $rcond.Num;
        my int $r = 0;
        loop (my int $i = 0; $i < $k; $i = $i + 1) {
            $r = $r + 1 if $!S.AT-POS($i).Num > $cutoff;
        }
        $r
    }

    #| 2-norm condition number S[0] / S[k-1] (Inf when singular).
    method cond(--> Num:D) {
        my int $k = $!S.shape[0].Int;
        my num64 $smin = $!S.AT-POS($k - 1).Num;
        $smin == 0e0 ?? Inf !! ($!S.AT-POS(0).Num / $smin).Num
    }

    method !solve-cols(@B, int $m, int $nrhs, Real:D $rcond) {
        my int $k = $!S.shape[0].Int;
        my int $n = $!Vt.shape[1].Int;
        my num64 $smax = $!S.AT-POS(0).Num;
        my num64 $cutoff = ($m max $n) * $smax * $rcond.Num;
        # Y = diag(S^+) * U^H * B (k x nrhs)
        my @Y = (^$k).map(-> $i {
            my num64 $si = $!S.AT-POS($i).Num;
            if $si <= $cutoff {
                [0e0 xx $nrhs]
            }
            else {
                [(^$nrhs).map(-> $jr {
                    my $acc = 0e0;
                    loop (my int $r = 0; $r < $m; $r = $r + 1) {
                        $acc = $acc + s-conj($!U.AT-POS($r, $i)) * @B[$r][$jr];
                    }
                    $acc / $si
                })]
            }
        });
        my @X;
        loop (my int $j = 0; $j < $n; $j = $j + 1) {
            my @rx;
            loop (my int $jr = 0; $jr < $nrhs; $jr = $jr + 1) {
                my $acc = 0e0;
                loop (my int $i = 0; $i < $k; $i = $i + 1) { $acc = $acc + s-conj($!Vt.AT-POS($i, $j)) * @Y[$i][$jr] }
                @rx.push($acc);
            }
            @X.push(@rx);
        }
        @X
    }

    proto method solve(|) {*}
    multi method solve(VectorInput \b, Real:D :$rcond = $*TOLERANCE --> TypedVector) {
        my int $m = $!U.shape[0].Int;
        my (@vb, $, $) := extract-exact-vec(b, 'SVD.solve');
        X::Math::Linalg::DimensionMismatch.new(operation => 'SVD.solve', expected => "length $m", got => "length {@vb.elems}").throw
            if @vb.elems != $m;
        my @X = self!solve-cols(@vb.map({ [$_ ~~ Complex ?? $_.Complex !! $_.Num] }), $m, 1, $rcond);
        wrap-fact-vec(@X.map(*[0]), b, $!U)
    }
    multi method solve(MatrixInput \B, Real:D :$rcond = $*TOLERANCE --> TypedMatrix) {
        my int $m = $!U.shape[0].Int;
        my int $n = $!Vt.shape[1].Int;
        my (@mb, int $bm, int $nrhs, $, $) := extract-exact-mat(B, 'SVD.solve');
        X::Math::Linalg::DimensionMismatch.new(operation => 'SVD.solve', expected => "$m rows", got => "$bm rows").throw
            if $bm != $m;
        my @Bnum = @mb.map(-> @rw { [@rw.map({ $_ ~~ Complex ?? $_.Complex !! $_.Num })] });
        my @X = self!solve-cols(@Bnum, $m, $nrhs, $rcond);
        wrap-fact-mat(@X, $n, $nrhs, B, $!U)
    }
}

#| Hermitian / Symmetric eigendecomposition A = V * diag(values) * V^H supporting ($values, $vectors) destructuring.
class Eigen does Factorization does Positional does Iterable is export {
    has TypedVector $.values  is required;
    has TypedMatrix $.vectors is required;

    method shape(--> List:D) { $!vectors.shape }
    method elems(--> Int:D)  { 2 }
    method EXISTS-POS(Int:D $i --> Bool:D) { 0 <= $i <= 1 }
    method AT-POS(Int:D $i) {
        return $!values  if $i == 0;
        return $!vectors if $i == 1;
        Failure.new(X::OutOfRange.new(:what<index>, :got($i), :range(0..1)))
    }
    method iterator() { ($!values, $!vectors).iterator }
    method Capture(--> Capture:D) { \($!values, $!vectors) }

    method det(--> Num:D) {
        my int $n = $!values.shape[0].Int;
        my num64 $p = 1e0;
        loop (my int $i = 0; $i < $n; $i = $i + 1) { $p = $p * $!values.AT-POS($i).Num }
        $p.Num
    }

    method !solve-cols(@B, int $n, int $nrhs) {
        loop (my int $i = 0; $i < $n; $i = $i + 1) {
            X::Math::Linalg::Singular.new(operation => 'Eigen.solve', info => $i + 1).throw
                if abs($!values.AT-POS($i).Num) <= $*TOLERANCE;
        }
        my @Y = (^$n).map(-> $k {
            my num64 $lam = $!values.AT-POS($k).Num;
            [(^$nrhs).map(-> $jr {
                my $acc = 0e0;
                loop (my int $r = 0; $r < $n; $r = $r + 1) {
                    $acc = $acc + s-conj($!vectors.AT-POS($r, $k)) * @B[$r][$jr];
                }
                $acc / $lam
            })]
        });
        my @X;
        loop (my int $r = 0; $r < $n; $r = $r + 1) {
            my @rx;
            loop (my int $jr = 0; $jr < $nrhs; $jr = $jr + 1) {
                my $acc = 0e0;
                loop (my int $k = 0; $k < $n; $k = $k + 1) { $acc = $acc + $!vectors.AT-POS($r, $k) * @Y[$k][$jr] }
                @rx.push($acc);
            }
            @X.push(@rx);
        }
        @X
    }

    proto method solve(|) {*}
    multi method solve(VectorInput \b --> TypedVector) {
        my int $n = $!values.shape[0].Int;
        my (@vb, $, $) := extract-exact-vec(b, 'Eigen.solve');
        X::Math::Linalg::DimensionMismatch.new(operation => 'Eigen.solve', expected => "length $n", got => "length {@vb.elems}").throw
            if @vb.elems != $n;
        my @X = self!solve-cols(@vb.map({ [$_ ~~ Complex ?? $_.Complex !! $_.Num] }), $n, 1);
        wrap-fact-vec(@X.map(*[0]), b, $!vectors)
    }
    multi method solve(MatrixInput \B --> TypedMatrix) {
        my int $n = $!values.shape[0].Int;
        my (@mb, int $bm, int $nrhs, $, $) := extract-exact-mat(B, 'Eigen.solve');
        X::Math::Linalg::DimensionMismatch.new(operation => 'Eigen.solve', expected => "$n rows", got => "$bm rows").throw
            if $bm != $n;
        my @Bnum = @mb.map(-> @rw { [@rw.map({ $_ ~~ Complex ?? $_.Complex !! $_.Num })] });
        my @X = self!solve-cols(@Bnum, $n, $nrhs);
        wrap-fact-mat(@X, $n, $nrhs, B, $!vectors)
    }
}
