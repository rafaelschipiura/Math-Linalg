use v6.d;

unit module Math::Linalg::Decomp;

=begin pod

=head1 NAME

Math::Linalg::Decomp - Reusable typed matrix factorizations (LU, Cholesky, QR, SVD, Eigen)

=head1 SYNOPSIS

=begin code :lang<raku>

use Math::Linalg;

my $lu = lu([[2, 1], [1, 2]]);
my ($P, $L, $U) = $lu;              # Positional destructuring
my @x1 := $lu.solve([1, 0]);        # O(n^2) forward/back substitution
my @x2 := solve($lu, [3, 3]);       # Polymorphic solve(Factorization:D, ...)

my $sv = svd([[1e0, 2e0], [3e0, 4e0], [5e0, 6e0]]);
say ($sv.rank, $sv.cond);
my @lsq := $sv.solve([1e0, 2e0, 3e0]);

=end code

=head1 DESCRIPTION

C<Math::Linalg::Decomp> provides typed factorization objects returned by C<lu>, C<cholesky>, C<qr>, C<svd>, and C<eigh>. Every factorization class composes C<Factorization>, C<Positional>, and C<Iterable> (plus C<.Capture> for C<:=> binding), allowing callers to either destructure factors positionally or reuse the factorization object for $O(n^2)$ linear and least-squares solves, determinants, inverses, numerical rank, and condition numbers without re-factoring.

=head1 CLASSES

=end pod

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
    #| Unit lower-triangular factor L of shape (n, n).
    has TypedMatrix $.L is required;
    #| Upper-triangular factor U of shape (n, n).
    has TypedMatrix $.U is required;
    #| 0-based row permutation vector p where row i of P * A is row p[i] of A.
    has Int @.pivots is required;
    #| Number of row transpositions performed during partial pivoting (determines sign (-1)**swaps).
    has Int:D $.swaps = 0;

    #| Matrix dimensions (n, n) of the factored square matrix.
    method shape(--> List:D) { $!U.shape }
    #| Number of positional factors (3: P, L, U).
    method elems(--> Int:D)  { 3 }
    #| True for valid factor indices 0 (P), 1 (L), and 2 (U).
    method EXISTS-POS(Int:D $i --> Bool:D) { 0 <= $i <= 2 }

    #| Materialize the permutation matrix P (Array[Int] of shape (n, n)) such that P * A = L * U.
    method P(--> TypedMatrix) {
        my int $n = @!pivots.elems;
        my @rows = (^$n).map(-> $i {
            my int $col = @!pivots[$i];
            [(^$n).map(-> $j { $j == $col ?? 1 !! 0 })]
        });
        pack-typed-mat(@rows, $n, $n, :force-of(Int))
    }

    #| Positional factor access: [0] -> P, [1] -> L, [2] -> U; out-of-range returns Failure(X::OutOfRange).
    method AT-POS(Int:D $i --> Any) {
        return self.P if $i == 0;
        return $!L    if $i == 1;
        return $!U    if $i == 2;
        Failure.new(X::OutOfRange.new(:what<index>, :got($i), :range(0..2)))
    }
    #| Iterate over (P, L, U) for list assignment my ($P, $L, $U) = $lu.
    method iterator(--> Iterator:D) { (self.P, $!L, $!U).iterator }
    #| Capture \(P, L, U) for signature binding my ($P, $L, $U) := $lu.
    method Capture(--> Capture:D) { \(self.P, $!L, $!U) }

    #| Compute determinant (-1)**swaps * prod(diag(U)) in O(n) operations.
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

    #| Solve A * x = b or A * X = B in O(n^2 * nrhs) using forward and back substitution.
    proto method solve($rhs --> TypedResult) {*}
    #| Solve A * x = b for a 1D vector right-hand side b.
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
    #| Solve A * X = B for a 2D matrix of multiple right-hand sides B.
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

    #| Compute matrix inverse A^-1 from the precomputed LU factors.
    method inv(--> TypedMatrix) {
        my int $n = @!pivots.elems;
        my @I = (^$n).map(-> $i { [(^$n).map(-> $j { $i == $j ?? 1 !! 0 })] });
        my @X = lu-solve-columns(mat-to-rows($!L), mat-to-rows($!U), @!pivots, @I, $n, $n, 'inv');
        wrap-fact-mat(@X, $n, $n, Mu, $!U)
    }
}

#| Reusable Cholesky factorization A = L * L^H acting both as lower-triangular matrix L and O(n^2) Factorization.
class Cholesky does Factorization does Positional does Iterable is export {
    #| Lower-triangular Cholesky factor L such that A = L * L^H.
    has TypedMatrix $.L is required;

    #| Matrix dimensions (n, n) of L.
    method shape(--> List:D) { $!L.shape }
    #| Scalar element type of L.
    method of(--> Mu)        { $!L.of }
    #| Number of rows n in L.
    method elems(--> Int:D)  { $!L.shape[0].Int }
    #| True when row index $i is within 0 ..^ n.
    method EXISTS-POS(Int:D $i --> Bool:D) { 0 <= $i < self.elems }

    #| Conjugate-transpose upper-triangular factor U = L^H.
    method U(--> TypedMatrix) {
        exact-transpose($!L, :conj)
    }

    #| Index into the lower-triangular factor L by row ($i) or element ($i, $j).
    proto method AT-POS(Int:D $i, | --> Any:D) {*}
    #| Return row $i of L as an Array.
    multi method AT-POS(Int:D $i --> Array:D) {
        my int $c = $!L.shape[1].Int;
        [(^$c).map(-> $j { $!L.AT-POS($i, $j) })]
    }
    #| Return scalar element L[$i; $j].
    multi method AT-POS(Int:D $i, Int:D $j --> Numeric:D) { $!L.AT-POS($i, $j) }

    #| Iterate over elements of L in row-major order.
    method iterator(--> Iterator:D) {
        my ($r, $c) = $!L.shape;
        gather {
            for ^$r -> $i {
                for ^$c -> $j { take $!L.AT-POS($i, $j) }
            }
        }.iterator
    }

    #| Compute positive real determinant det(A) = prod(Re(diag(L)))^2 in O(n) operations.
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

    #| Solve SPD/HPD system (L * L^H) * X = B in O(n^2 * nrhs) via triangular sweeps.
    proto method solve($rhs --> TypedResult) {*}
    #| Solve (L * L^H) * x = b for a 1D vector right-hand side b.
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
    #| Solve (L * L^H) * X = B for a 2D matrix of multiple right-hand sides B.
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

    #| Compute inverse A^-1 = (L * L^H)^-1 from the Cholesky factor L.
    method inv(--> TypedMatrix) {
        my int $n = $!L.shape[0].Int;
        my @I = (^$n).map(-> $i { [(^$n).map(-> $j { $i == $j ?? 1e0 !! 0e0 })] });
        my @X = self!solve-cols(@I, $n, $n);
        wrap-fact-mat(@X, $n, $n, Mu, $!L)
    }
}

#| Reduced QR factorization A = Q * R supporting Positional/Capture destructuring ($Q, $R) and least-squares .solve.
class QR does Factorization does Positional does Iterable is export {
    #| Orthonormal / unitary factor Q of shape (m, k) where k = min(m, n).
    has TypedMatrix $.Q is required;
    #| Upper-triangular / trapezoidal factor R of shape (k, n).
    has TypedMatrix $.R is required;

    #| Original matrix dimensions (m, n).
    method shape(--> List:D) { ($!Q.shape[0], $!R.shape[1]) }
    #| Number of positional factors (2: Q, R).
    method elems(--> Int:D)  { 2 }
    #| True for valid factor indices 0 (Q) and 1 (R).
    method EXISTS-POS(Int:D $i --> Bool:D) { 0 <= $i <= 1 }
    #| Positional factor access: [0] -> Q, [1] -> R; out-of-range returns Failure(X::OutOfRange).
    method AT-POS(Int:D $i --> Any) {
        return $!Q if $i == 0;
        return $!R if $i == 1;
        Failure.new(X::OutOfRange.new(:what<index>, :got($i), :range(0..1)))
    }
    #| Iterate over (Q, R) for list assignment my ($Q, $R) = $qr.
    method iterator(--> Iterator:D) { ($!Q, $!R).iterator }
    #| Capture \(Q, R) for signature binding my ($Q, $R) := $qr.
    method Capture(--> Capture:D) { \($!Q, $!R) }

    method !solve-cols(@B, int $m, int $nrhs) {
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

    #| Solve full-column-rank square or overdetermined least-squares problem min ||A * X - B||_2 via R * X = Q^H * B.
    proto method solve($rhs --> TypedResult) {*}
    #| Solve min ||A * x - b||_2 for a 1D vector right-hand side b (m >= n).
    multi method solve(VectorInput \b --> TypedVector) {
        my int $m = $!Q.shape[0].Int;
        my (@vb, $, $) := extract-exact-vec(b, 'QR.solve');
        X::Math::Linalg::DimensionMismatch.new(operation => 'QR.solve', expected => "length $m", got => "length {@vb.elems}").throw
            if @vb.elems != $m;
        my @X = self!solve-cols(@vb.map({ [$_ ~~ Complex ?? $_.Complex !! $_.Num] }), $m, 1);
        wrap-fact-vec(@X.map(*[0]), b, $!Q)
    }
    #| Solve min ||A * X - B||_F for a 2D matrix of multiple right-hand sides B (m >= n).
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
    #| Left singular vectors U of shape (m, k) where k = min(m, n).
    has TypedMatrix $.U  is required;
    #| Non-negative real singular values S of shape (k,) sorted in descending order.
    has TypedVector $.S  is required;
    #| Conjugate-transposed right singular vectors V^H of shape (k, n).
    has TypedMatrix $.Vt is required;

    #| Original matrix dimensions (m, n).
    method shape(--> List:D) { ($!U.shape[0], $!Vt.shape[1]) }
    #| Number of positional factors (3: U, S, Vt).
    method elems(--> Int:D)  { 3 }
    #| True for valid factor indices 0 (U), 1 (S), and 2 (Vt).
    method EXISTS-POS(Int:D $i --> Bool:D) { 0 <= $i <= 2 }
    #| Positional factor access: [0] -> U, [1] -> S, [2] -> Vt; out-of-range returns Failure(X::OutOfRange).
    method AT-POS(Int:D $i --> Any) {
        return $!U  if $i == 0;
        return $!S  if $i == 1;
        return $!Vt if $i == 2;
        Failure.new(X::OutOfRange.new(:what<index>, :got($i), :range(0..2)))
    }
    #| Iterate over (U, S, Vt) for list assignment my ($U, $S, $Vt) = $svd.
    method iterator(--> Iterator:D) { ($!U, $!S, $!Vt).iterator }
    #| Capture \(U, S, Vt) for signature binding my ($U, $S, $Vt) := $svd.
    method Capture(--> Capture:D) { \($!U, $!S, $!Vt) }

    #| Right singular vectors matrix V = Vt^H of shape (n, k).
    method V(--> TypedMatrix) { exact-transpose($!Vt, :conj) }

    #| Numerical rank counting singular values exceeding max(m, n) * S[0] * $rcond.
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

    #| Spectral 2-norm condition number S[0] / S[k-1] (Inf when numerically singular).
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

    #| Compute minimum-norm pseudoinverse least-squares solution X = V * diag(S^+) * U^H * B (supports rank-deficient & wide matrices).
    proto method solve($rhs, | --> TypedResult) {*}
    #| Minimum-norm least-squares solution x = A^+ * b for 1D vector b, zeroing singular values <= max(m, n) * S[0] * $rcond.
    multi method solve(VectorInput \b, Real:D :$rcond = $*TOLERANCE --> TypedVector) {
        my int $m = $!U.shape[0].Int;
        my (@vb, $, $) := extract-exact-vec(b, 'SVD.solve');
        X::Math::Linalg::DimensionMismatch.new(operation => 'SVD.solve', expected => "length $m", got => "length {@vb.elems}").throw
            if @vb.elems != $m;
        my @X = self!solve-cols(@vb.map({ [$_ ~~ Complex ?? $_.Complex !! $_.Num] }), $m, 1, $rcond);
        wrap-fact-vec(@X.map(*[0]), b, $!U)
    }
    #| Minimum-norm least-squares solution X = A^+ * B for 2D matrix B, zeroing singular values <= max(m, n) * S[0] * $rcond.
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
    #| Real eigenvalues of shape (n,) sorted in ascending order.
    has TypedVector $.values  is required;
    #| Orthonormal / unitary matrix V of column eigenvectors of shape (n, n).
    has TypedMatrix $.vectors is required;

    #| Matrix dimensions (n, n).
    method shape(--> List:D) { $!vectors.shape }
    #| Number of positional factors (2: values, vectors).
    method elems(--> Int:D)  { 2 }
    #| True for valid factor indices 0 (values) and 1 (vectors).
    method EXISTS-POS(Int:D $i --> Bool:D) { 0 <= $i <= 1 }
    #| Positional factor access: [0] -> values, [1] -> vectors; out-of-range returns Failure(X::OutOfRange).
    method AT-POS(Int:D $i --> Any) {
        return $!values  if $i == 0;
        return $!vectors if $i == 1;
        Failure.new(X::OutOfRange.new(:what<index>, :got($i), :range(0..1)))
    }
    #| Iterate over (values, vectors) for list assignment my ($w, $V) = $eig.
    method iterator(--> Iterator:D) { ($!values, $!vectors).iterator }
    #| Capture \(values, vectors) for signature binding my ($w, $V) := $eig.
    method Capture(--> Capture:D) { \($!values, $!vectors) }

    #| Compute determinant prod(values) in O(n) operations.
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

    #| Solve spectral system A * X = B via V * diag(1 / values) * V^H * B in O(n^2 * nrhs).
    proto method solve($rhs --> TypedResult) {*}
    #| Solve A * x = b for a 1D vector right-hand side b using spectral decomposition.
    multi method solve(VectorInput \b --> TypedVector) {
        my int $n = $!values.shape[0].Int;
        my (@vb, $, $) := extract-exact-vec(b, 'Eigen.solve');
        X::Math::Linalg::DimensionMismatch.new(operation => 'Eigen.solve', expected => "length $n", got => "length {@vb.elems}").throw
            if @vb.elems != $n;
        my @X = self!solve-cols(@vb.map({ [$_ ~~ Complex ?? $_.Complex !! $_.Num] }), $n, 1);
        wrap-fact-vec(@X.map(*[0]), b, $!vectors)
    }
    #| Solve A * X = B for a 2D matrix of multiple right-hand sides B using spectral decomposition.
    multi method solve(MatrixInput \B --> TypedMatrix) {
        my int $n = $!values.shape[0].Int;
        my (@mb, int $bm, int $nrhs, $, $) := extract-exact-mat(B, 'solve');
        X::Math::Linalg::DimensionMismatch.new(operation => 'Eigen.solve', expected => "$n rows", got => "$bm rows").throw
            if $bm != $n;
        my @Bnum = @mb.map(-> @rw { [@rw.map({ $_ ~~ Complex ?? $_.Complex !! $_.Num })] });
        my @X = self!solve-cols(@Bnum, $n, $nrhs);
        wrap-fact-mat(@X, $n, $nrhs, B, $!vectors)
    }
}

=begin pod

=head1 AUTHOR

Rafael Alisson Schipiura <rafaelschipiura@gmail.com>

=head1 COPYRIGHT AND LICENSE

Copyright 2026 Rafael Alisson Schipiura

This library is free software; you can redistribute it and/or modify it under the Artistic License 2.0.

=end pod
