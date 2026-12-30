use v6.d;

unit module Math::Linalg::Exact;

=begin pod

=head1 NAME

Math::Linalg::Exact - Exact Raku-native rational, integer, complex, and algebraic linear algebra kernels

=head1 SYNOPSIS

=begin code :lang<raku>

use Math::Linalg::Exact;

say exact-det([[1, 2], [3, 4]]);           # -2 (exact Int via Bareiss fraction-free elimination)
my @x := exact-solve-vec([[2, 1], [1, 2]], [1, 0]); # Array[Rat] shape (2,) -> [<2/3>, <-1/3>]

=end code

=head1 DESCRIPTION

C<Math::Linalg::Exact> implements Raku's exact-first linear algebra path, preserving unbounded C<Int>, exact C<Rat> / C<FatRat> (honoring C<$*RAT-OVERFLOW>), C<Complex>, C<Allomorph>s, numeric C<Enumeration>s, and custom C<AlgebraicScalar> types (such as symbolic expressions or forward-mode dual numbers) without premature IEEE-754 C<num64> narrowing. Integer determinants use the fraction-free Bareiss algorithm; general linear systems, inverses, and LU factorizations use partial-pivoting Gaussian elimination over Raku's native scalar tower.

=head1 ROLES AND ROUTINES

=end pod

use Math::Linalg::Buffer;
use Math::Linalg::Exception;
use Math::Linalg::Types;

#| Extensible algebraic scalar protocol allowing downstream non-core types (such as Math::Symbolic
#| expressions or Autograd Dual numbers) to flow through exact linear algebra without circular imports.
role AlgebraicScalar does Numeric is export { # UNCOVERABLE
    #| Lift a plain Raku Numeric scalar into this algebraic domain.
    method alg-coerce($val --> AlgebraicScalar:D)        { ... } # UNCOVERABLE
    #| Algebraic addition self + $other.
    method alg-add($other --> AlgebraicScalar:D)         { ... } # UNCOVERABLE
    #| Algebraic subtraction self - $other.
    method alg-sub($other --> AlgebraicScalar:D)         { ... } # UNCOVERABLE
    #| Algebraic multiplication self * $other.
    method alg-mul($other --> AlgebraicScalar:D)         { ... } # UNCOVERABLE
    #| Algebraic division self / $other.
    method alg-div($other --> AlgebraicScalar:D)         { ... } # UNCOVERABLE
    #| Algebraic unary negation -self.
    method alg-neg(--> AlgebraicScalar:D)                { ... } # UNCOVERABLE
    #| Algebraic complex/Hermitian conjugation (defaults to self for real algebraic domains).
    method alg-conj(--> AlgebraicScalar:D)               { self }
    #| True when this scalar is algebraically identically zero (used for pivot selection).
    method alg-is-zero(--> Bool:D)                       { ... } # UNCOVERABLE
}

#| Internal exact scalar/container helper s-bin.
sub s-bin(&alg-fn, &core-op, \a, \b --> Numeric:D) is export(:DEFAULT, :helpers) {
    a ~~ AlgebraicScalar
        ?? &alg-fn(a, b)
        !! (b ~~ AlgebraicScalar ?? &alg-fn(b.alg-coerce(a), b) !! &core-op(a, b))
}
#| Internal exact scalar/container helper s-add.
sub s-add(\a, \b --> Numeric:D) is export(:DEFAULT, :helpers) { s-bin(-> \x, \y { x.alg-add(y) }, &infix:<+>, a, b) }
#| Internal exact scalar/container helper s-sub.
sub s-sub(\a, \b --> Numeric:D) is export(:DEFAULT, :helpers) { s-bin(-> \x, \y { x.alg-sub(y) }, &infix:<->, a, b) }
#| Internal exact scalar/container helper s-mul.
sub s-mul(\a, \b --> Numeric:D) is export(:DEFAULT, :helpers) { s-bin(-> \x, \y { x.alg-mul(y) }, &infix:<*>, a, b) }
#| Internal exact scalar/container helper s-div.
sub s-div(\a, \b --> Numeric:D) is export(:DEFAULT, :helpers) { s-bin(-> \x, \y { x.alg-div(y) }, &infix:</>, a, b) }
#| Internal exact scalar/container helper s-neg.
sub s-neg(\a --> Numeric:D)     is export(:DEFAULT, :helpers) { a ~~ AlgebraicScalar ?? a.alg-neg  !! -a }
#| Internal exact scalar/container helper s-conj.
sub s-conj(\a --> Numeric:D)    is export(:DEFAULT, :helpers) { a ~~ AlgebraicScalar ?? a.alg-conj !! (a ~~ Complex ?? a.conj !! a) }

#| Validate and normalize a Raku scalar (narrowing Allomorphs/NumericEnumerations when $narrow is True).
sub to-raku-scalar(Mu \val, Str:D $op, Bool :$narrow = True --> Any:D) is export(:DEFAULT, :helpers) {
    if !val.defined {
        X::Math::Linalg::InvalidArgument.new(
            operation => $op,
            reason    => 'Undefined/NA element encountered; impute or drop missing values first',
        ).throw;
    }
    if !$narrow && (val ~~ Allomorph || (val ~~ Enumeration && val ~~ Numeric)) {
        return val;
    }
    given val {
        when Bool            { val ?? 1 !! 0 }
        when AlgebraicScalar { val }
        when IntStr          { val.Int }
        when RatStr          { val.Rat }
        when NumStr          { val.Num }
        when ComplexStr      { val.Complex }
        when Int             { val + 0 }
        when Rational        { val }
        when Numeric         { val }
        default {
            X::Math::Linalg::InvalidArgument.new(
                operation => $op,
                reason    => "Non-numeric element of type {val.^name}; encode nominal data first",
            ).throw;
        }
    }
}

#| Internal exact scalar/container helper is-zero-pivot.
sub is-zero-pivot(Numeric:D $v --> Bool:D) is export(:DEFAULT, :helpers) {
    $v ~~ AlgebraicScalar
        ?? $v.alg-is-zero
        !! ($v ~~ Num || $v ~~ Complex ?? $v.abs <= $*TOLERANCE !! so ($v == 0))
}

#| Extract 1D vector preserving Raku scalar types: returns (@elems, Bool $all-int, $proto).
sub extract-exact-vec(VectorInput \v, Str:D $op, Bool :$narrow = True --> List:D) is export(:DEFAULT, :helpers) {
    X::Math::Linalg::InvalidArgument.new(operation => $op, reason => 'Cannot operate on a lazy/infinite Iterable').throw
        if !(v ~~ VectorBuffer || v ~~ ContiguousBuffer) && v.is-lazy;
    my int $n = v ~~ VectorBuffer || v ~~ ContiguousBuffer ?? v.shape[0].Int !! v.elems;
    X::Math::Linalg::InvalidArgument.new(operation => $op, reason => 'Vector must be non-empty').throw if $n <= 0;
    my @out;
    my Bool $all-int = True;
    if v ~~ ContiguousBuffer && v.is-f-contiguous {
        my $ca = v.linalg-carray;
        loop (my int $i = 0; $i < $n; $i = $i + 1) { @out.push($ca[$i].Num) }
        return (@out, False, Mu);
    }
    loop (my int $i = 0; $i < $n; $i = $i + 1) {
        my $e = to-raku-scalar(v.AT-POS($i), $op, :$narrow);
        $all-int = False unless $e ~~ Int;
        @out.push($e);
    }
    (@out, $all-int, v ~~ VectorBuffer ?? v !! Mu)
}

#| Extract 2D matrix preserving Raku scalar types: returns (@rows, int $r, int $c, Bool $all-int, $proto).
sub extract-exact-mat(MatrixInput \m, Str:D $op, Bool :$narrow = True --> List:D) is export(:DEFAULT, :helpers) {
    my int $rows;
    my int $cols;
    my @mat;
    my Bool $all-int = True;

    if m ~~ ContiguousBuffer && m.is-f-contiguous {
        my @s = m.shape;
        ($rows, $cols) = (@s[0].Int, @s[1].Int);
        X::Math::Linalg::InvalidArgument.new(operation => $op, reason => 'Matrix must be non-empty').throw if $rows <= 0 || $cols <= 0;
        my $ca = m.linalg-carray;
        loop (my int $i = 0; $i < $rows; $i = $i + 1) {
            my @row;
            loop (my int $j = 0; $j < $cols; $j = $j + 1) { @row.push($ca[$j * $rows + $i].Num) }
            @mat.push(@row);
        }
        return (@mat, $rows, $cols, False, Mu);
    }
    if m ~~ MatrixBuffer || m ~~ ContiguousBuffer || m ~~ NativeMat2D || m ~~ ShapedMat2D {
        my @s = m.shape;
        ($rows, $cols) = (@s[0].Int, @s[1].Int);
        X::Math::Linalg::InvalidArgument.new(operation => $op, reason => 'Matrix must be non-empty').throw if $rows <= 0 || $cols <= 0;
        loop (my int $i = 0; $i < $rows; $i = $i + 1) {
            my @row;
            loop (my int $j = 0; $j < $cols; $j = $j + 1) {
                my $e = to-raku-scalar(m.AT-POS($i, $j), $op, :$narrow);
                $all-int = False unless $e ~~ Int;
                @row.push($e);
            }
            @mat.push(@row);
        }
    }
    else {
        $rows = m.elems;
        my $first = m.AT-POS(0);
        X::Math::Linalg::InvalidArgument.new(
            operation => $op,
            reason    => 'Cannot operate on a lazy/infinite row at index 0',
        ).throw if $first.is-lazy;
        my $r0 = $first ~~ Positional ?? $first !! $first.cache;
        $cols = $r0.elems;
        X::Math::Linalg::InvalidArgument.new(operation => $op, reason => 'Matrix must have at least 1 column').throw if $cols <= 0;
        loop (my int $i = 0; $i < $rows; $i = $i + 1) {
            my $raw-r = m.AT-POS($i);
            if !($raw-r ~~ Positional || $raw-r ~~ Seq) {
                X::Math::Linalg::InvalidArgument.new(
                    operation => $op,
                    reason    => "Ragged matrix at row $i: expected Positional row",
                ).throw;
            }
            X::Math::Linalg::InvalidArgument.new(
                operation => $op,
                reason    => "Cannot operate on a lazy/infinite row at index $i",
            ).throw if $raw-r.is-lazy;
            my $r = $raw-r ~~ Positional ?? $raw-r !! $raw-r.cache;
            if $r.elems != $cols {
                X::Math::Linalg::InvalidArgument.new(
                    operation => $op,
                    reason    => "Ragged matrix at row $i: expected $cols columns",
                ).throw;
            }
            my @row;
            loop (my int $j = 0; $j < $cols; $j = $j + 1) {
                my $e = to-raku-scalar($r.AT-POS($j), $op, :$narrow);
                $all-int = False unless $e ~~ Int;
                @row.push($e);
            }
            @mat.push(@row);
        }
    }

    (@mat, $rows, $cols, $all-int, m ~~ MatrixBuffer ?? m !! Mu)
}

#| Internal exact scalar/container helper wrap-exact-vec.
sub wrap-exact-vec(@vals, Mu $proto = Mu --> TypedVector) is export(:DEFAULT, :helpers) {
    pack-typed-vec(@vals, :$proto, :alg-role(AlgebraicScalar))
}

#| Internal exact scalar/container helper wrap-exact-mat.
sub wrap-exact-mat(@rows, int $r, int $c, Mu $proto = Mu --> TypedMatrix) is export(:DEFAULT, :helpers) {
    pack-typed-mat(@rows, $r, $c, :$proto, :alg-role(AlgebraicScalar))
}

#| Conjugate-linear inner product sum(conj(a_i) * b_i), preserving exact Int/Rat/FatRat/Complex/AlgebraicScalar.
sub exact-dot(VectorInput \a, VectorInput \b --> Numeric:D) is export(:DEFAULT, :helpers) {
    my (@va, $, $) := extract-exact-vec(a, 'dot');
    my (@vb, $, $) := extract-exact-vec(b, 'dot');
    if @va.elems != @vb.elems {
        X::Math::Linalg::DimensionMismatch.new(
            operation => 'dot', expected => "{@va.elems}", got => "{@vb.elems}",
        ).throw;
    }
    my $acc = s-mul(s-conj(@va[0]), @vb[0]);
    loop (my int $i = 1; $i < @va.elems; $i = $i + 1) {
        $acc = s-add($acc, s-mul(s-conj(@va[$i]), @vb[$i]));
    }
    $acc
}

#| Raku-native matrix-vector product A * x returning tightly-typed TypedVector.
sub exact-matvec(MatrixInput \A, VectorInput \x --> TypedVector) is export(:DEFAULT, :helpers) {
    my (@m, int $rows, int $cols, $, $) := extract-exact-mat(A, 'matvec');
    my (@vx, $, $v-proto) := extract-exact-vec(x, 'matvec');
    if $cols != @vx.elems {
        X::Math::Linalg::DimensionMismatch.new(
            operation => 'matvec', expected => "($rows x $cols) * ($cols)", got => "($rows x $cols) * ({@vx.elems})",
        ).throw;
    }
    my @res;
    loop (my int $i = 0; $i < $rows; $i = $i + 1) {
        my $acc = s-mul(@m[$i][0], @vx[0]);
        loop (my int $j = 1; $j < $cols; $j = $j + 1) {
            $acc = s-add($acc, s-mul(@m[$i][$j], @vx[$j]));
        }
        @res.push($acc);
    }
    wrap-exact-vec(@res, $v-proto)
}

#| Raku-native matrix-matrix product A * B returning tightly-typed TypedMatrix.
sub exact-matmul(MatrixInput \A, MatrixInput \B --> TypedMatrix) is export(:DEFAULT, :helpers) {
    my (@ma, int $m, int $k1, $, $pa) := extract-exact-mat(A, 'matmul');
    my (@mb, int $k2, int $n, $, $pb) := extract-exact-mat(B, 'matmul');
    if $k1 != $k2 {
        X::Math::Linalg::DimensionMismatch.new(
            operation => 'matmul', expected => "($m x $k1) * ($k1 x $n)", got => "($m x $k1) * ($k2 x $n)",
        ).throw;
    }
    my @res;
    loop (my int $i = 0; $i < $m; $i = $i + 1) {
        my @row;
        loop (my int $j = 0; $j < $n; $j = $j + 1) {
            my $acc = s-mul(@ma[$i][0], @mb[0][$j]);
            loop (my int $p = 1; $p < $k1; $p = $p + 1) {
                $acc = s-add($acc, s-mul(@ma[$i][$p], @mb[$p][$j]));
            }
            @row.push($acc);
        }
        @res.push(@row);
    }
    wrap-exact-mat(@res, $m, $n, $pa ~~ MatrixBuffer ?? $pa !! $pb)
}

#| Raku-native transpose (or conjugate transpose when :conj) preserving Allomorphs, Enums, and native arrays.
sub exact-transpose(MatrixInput \A, Bool :$conj = False --> TypedMatrix) is export(:DEFAULT, :helpers) {
    if !$conj && A ~~ NativeMat2D {
        my @s = A.shape;
        my int ($r, $c) = (@s[0].Int, @s[1].Int);
        my \N = A.of;
        my $out = array[N].new(:shape($c, $r));
        loop (my int $i = 0; $i < $r; $i = $i + 1) {
            loop (my int $j = 0; $j < $c; $j = $j + 1) {
                $out.ASSIGN-POS($j, $i, A.AT-POS($i, $j));
            }
        }
        return $out;
    }
    my (@ma, int $rows, int $cols, $, $proto) := extract-exact-mat(A, 'transpose', :narrow($conj));
    my @res = (^$cols).map(-> $j {
        [(^$rows).map(-> $i { $conj ?? s-conj(@ma[$i][$j]) !! @ma[$i][$j] })]
    });
    wrap-exact-mat(@res, $cols, $rows, $proto)
}

#| Exact/Algebraic partial-pivoting LU decomposition P * A = L * U.
sub exact-lu-raw(@A-in, int $n --> List:D) is export(:DEFAULT, :helpers) {
    my @U = @A-in.map({ [ |$_ ] });
    my @L = (^$n).map(-> $i { [(^$n).map(-> $j { $i == $j ?? 1 !! 0 })] });
    my Int @perm = ^$n;
    my int $swaps = 0;

    loop (my int $k = 0; $k < $n; $k = $k + 1) {
        my int $piv = -1;
        if @U[$k][$k] !~~ AlgebraicScalar && @U[$k][$k].abs ~~ Real {
            $piv = $k;
            my $maxv = @U[$k][$k].abs;
            loop (my int $r = $k + 1; $r < $n; $r = $r + 1) {
                my $v = @U[$r][$k].abs;
                if $v > $maxv { $maxv = $v; $piv = $r; }
            }
            $piv = -1 if is-zero-pivot($maxv);
        }
        else {
            loop (my int $r2 = $k; $r2 < $n; $r2 = $r2 + 1) {
                if !is-zero-pivot(@U[$r2][$k]) { $piv = $r2; last; }
            }
        }
        next if $piv < 0;

        if $piv != $k {
            my @tu = |@U[$k]; @U[$k] = [|@U[$piv]]; @U[$piv] = @tu;
            loop (my int $c0 = 0; $c0 < $k; $c0 = $c0 + 1) {
                my $tl = @L[$k][$c0]; @L[$k][$c0] = @L[$piv][$c0]; @L[$piv][$c0] = $tl;
            }
            my Int $tp = @perm[$k]; @perm[$k] = @perm[$piv]; @perm[$piv] = $tp;
            $swaps = $swaps + 1;
        }

        my $diag = @U[$k][$k];
        loop (my int $i = $k + 1; $i < $n; $i = $i + 1) {
            if is-zero-pivot(@U[$i][$k]) {
                @U[$i][$k] = 0;
                next;
            }
            my $f = s-div(@U[$i][$k], $diag);
            @L[$i][$k] = $f;
            @U[$i][$k] = 0;
            loop (my int $j = $k + 1; $j < $n; $j = $j + 1) {
                @U[$i][$j] = s-sub(@U[$i][$j], s-mul($f, @U[$k][$j]));
            }
        }
    }
    (@L, @U, @perm, $swaps)
}

#| Forward/back substitution on precomputed (@L, @U, @perm) across $nrhs right-hand-side columns.
sub lu-solve-columns(@L, @U, @perm, @B-in, int $n, int $nrhs, Str:D $op --> Array:D) is export(:DEFAULT, :helpers) {
    loop (my int $d = 0; $d < $n; $d = $d + 1) {
        X::Math::Linalg::Singular.new(operation => $op, info => $d + 1).throw
            if is-zero-pivot(@U[$d][$d]);
    }
    my @Y = (^$n).map(-> $i { [ |@B-in[@perm[$i]] ] });
    loop (my int $i = 0; $i < $n; $i = $i + 1) {
        loop (my int $jr = 0; $jr < $nrhs; $jr = $jr + 1) {
            my $s = @Y[$i][$jr];
            loop (my int $c = 0; $c < $i; $c = $c + 1) {
                $s = s-sub($s, s-mul(@L[$i][$c], @Y[$c][$jr]));
            }
            @Y[$i][$jr] = $s;
        }
    }
    my @X = (^$n).map({ [0 xx $nrhs] });
    loop (my int $r = $n - 1; $r >= 0; $r = $r - 1) {
        my $diag = @U[$r][$r];
        loop (my int $jr = 0; $jr < $nrhs; $jr = $jr + 1) {
            my $s = @Y[$r][$jr];
            loop (my int $c = $r + 1; $c < $n; $c = $c + 1) {
                $s = s-sub($s, s-mul(@U[$r][$c], @X[$c][$jr]));
            }
            @X[$r][$jr] = s-div($s, $diag);
        }
    }
    @X
}

#| Raku-native determinant: Bareiss fraction-free Int algorithm for Int matrices; exact LU otherwise.
sub exact-det(MatrixInput \A --> Numeric:D) is export(:DEFAULT, :helpers) {
    my (@m, int $rows, int $cols, Bool $all-int, $) := extract-exact-mat(A, 'det');
    if $rows != $cols {
        X::Math::Linalg::DimensionMismatch.new(
            operation => 'det', expected => 'square (n x n)', got => "($rows x $cols)",
        ).throw;
    }
    my int $n = $rows;

    if $all-int {
        my Int $sign = 1;
        my Int $prev-piv = 1;
        loop (my int $k = 0; $k < $n; $k = $k + 1) {
            if @m[$k][$k] == 0 {
                my int $swap = -1;
                loop (my int $r = $k + 1; $r < $n; $r = $r + 1) {
                    if @m[$r][$k] != 0 { $swap = $r; last; }
                }
                return 0 if $swap < 0;
                my @tmp = |@m[$k];
                @m[$k] = [|@m[$swap]];
                @m[$swap] = @tmp;
                $sign = -$sign;
            }
            my Int $piv = @m[$k][$k];
            loop (my int $i = $k + 1; $i < $n; $i = $i + 1) {
                loop (my int $j = $k + 1; $j < $n; $j = $j + 1) {
                    @m[$i][$j] = ($piv * @m[$i][$j] - @m[$i][$k] * @m[$k][$j]) div $prev-piv;
                }
            }
            $prev-piv = $piv;
        }
        return $sign * @m[$n - 1][$n - 1];
    }

    my ($, @U, $, int $swaps) := exact-lu-raw(@m, $n);
    loop (my int $d = 0; $d < $n; $d = $d + 1) {
        if is-zero-pivot(@U[$d][$d]) {
            return @U[$d][$d] ~~ AlgebraicScalar ?? 0 !! 0.Rat;
        }
    }
    my $det = @U[0][0];
    loop (my int $i = 1; $i < $n; $i = $i + 1) {
        $det = s-mul($det, @U[$i][$i]);
    }
    ($swaps +& 1) ?? s-neg($det) !! $det
}

#| Raku-native 1D linear system solver A * x = b returning TypedVector.
sub exact-solve-vec(MatrixInput \A, VectorInput \b --> TypedVector) is export(:DEFAULT, :helpers) {
    my (@ma, int $m, int $n, $, $) := extract-exact-mat(A, 'solve');
    X::Math::Linalg::DimensionMismatch.new(operation => 'solve', expected => 'square (n x n)', got => "($m x $n)").throw
        if $m != $n;
    my (@vb, $, $v-proto) := extract-exact-vec(b, 'solve');
    if @vb.elems != $n {
        X::Math::Linalg::DimensionMismatch.new(
            operation => 'solve', expected => "length $n", got => "length {@vb.elems}",
        ).throw;
    }
    my (@L, @U, @perm, $) := exact-lu-raw(@ma, $n);
    my @X = lu-solve-columns(@L, @U, @perm, @vb.map({ [$_] }), $n, 1, 'solve');
    wrap-exact-vec(@X.map(*[0]), $v-proto)
}

#| Raku-native 2D linear system solver A * X = B returning TypedMatrix.
sub exact-solve-mat(MatrixInput \A, MatrixInput \b --> TypedMatrix) is export(:DEFAULT, :helpers) {
    my (@ma, int $m, int $n, $, $pa) := extract-exact-mat(A, 'solve');
    X::Math::Linalg::DimensionMismatch.new(operation => 'solve', expected => 'square (n x n)', got => "($m x $n)").throw
        if $m != $n;
    my (@mb, int $bm, int $nrhs, $, $pb) := extract-exact-mat(b, 'solve');
    if $bm != $n {
        X::Math::Linalg::DimensionMismatch.new(
            operation => 'solve', expected => "$n rows", got => "$bm rows",
        ).throw;
    }
    my (@L, @U, @perm, $) := exact-lu-raw(@ma, $n);
    my @X = lu-solve-columns(@L, @U, @perm, @mb, $n, $nrhs, 'solve');
    wrap-exact-mat(@X, $n, $nrhs, $pb ~~ MatrixBuffer ?? $pb !! $pa)
}

#| Raku-native matrix inverse A^-1 returning TypedMatrix.
sub exact-inv(MatrixInput \A --> TypedMatrix) is export(:DEFAULT, :helpers) {
    my (@ma, int $m, int $n, $, $proto) := extract-exact-mat(A, 'inv');
    if $m != $n {
        X::Math::Linalg::DimensionMismatch.new(
            operation => 'inv', expected => 'square (n x n)', got => "($m x $n)",
        ).throw;
    }
    my @I = (^$n).map(-> $i { [(^$n).map(-> $j { $i == $j ?? 1 !! 0 })] });
    my (@L, @U, @perm, $) := exact-lu-raw(@ma, $n);
    my @X = lu-solve-columns(@L, @U, @perm, @I, $n, $n, 'inv');
    wrap-exact-mat(@X, $n, $n, $proto)
}

=begin pod

=head1 AUTHOR

Rafael Alisson Schipiura <rafaelschipiura@gmail.com>

=head1 COPYRIGHT AND LICENSE

Copyright 2026 Rafael Alisson Schipiura

This library is free software; you can redistribute it and/or modify it under the Artistic License 2.0.

=end pod
