use v6.d;

unit module Math::Linalg::Types;

=begin pod

=head1 NAME

Math::Linalg::Types - Explicit input/output subsets and tightly-typed shaped array constructors

=head1 SYNOPSIS

=begin code :lang<raku>

use Math::Linalg::Types;

my @v := pack-typed-vec([1, 2, 3]);         # Array[Int] of shape (3,)
my @m := pack-typed-mat([[1.5, 2.0]], 1, 2); # Array[Rat] of shape (1, 2)
say @v ~~ TypedVector;                       # True
say @m ~~ TypedMatrix;                       # True

=end code

=head1 DESCRIPTION

C<Math::Linalg::Types> defines the explicit Raku C<subset> constraints used across C<Math::Linalg>'s multi-dispatch signatures and return contracts, together with scalar-lattice inference and shaped array allocation helpers so vector and matrix outputs always carry their tightest concrete element type (C<Int>, C<Rat>, C<FatRat>, C<Complex>, C<num64>, C<num32>, C<int64>, C<Allomorph>, C<Enumeration>, or C<AlgebraicScalar>) rather than untyped C<Array[Mu]>.

=head1 SUBSETS AND HELPERS

=end pod

use NativeCall;
use Math::Linalg::Buffer;

#| Strictly positive integer dimension (n >= 1).
subset PositiveInt is export of Int:D where * > 0;

#| Supported explicit element type objects for matrix constructors such as eye($n, :of(...)).
subset ScalarType is export of Numeric:U where {
    $_ === Int || $_ === Rat || $_ === FatRat || $_ === Num || $_ === Complex
    || $_ === num64 || $_ === num32 || $_ === int64
};

# --- Explicit 1D Vector Input & Output Subsets ---

#| Zero-copy or strided 1D CArray[num64] buffer container.
subset ContiguousVec1D is export of ContiguousBuffer:D where { .shape.elems == 1 };

#| Native Raku 1D numeric array (e.g. array[num64], array[num32], array[int64], shaped (n,) or dynamic (*,)).
subset NativeVec1D is export of array:D where {
    .of ~~ Numeric && .shape.elems == 1
};

#| Shaped Raku 1D boxed Array (e.g. Array[Int], Array[Rat], Array[Complex], or @[n]).
subset ShapedVec1D is export of Array:D where {
    .shape.elems == 1 && !(.shape[0] ~~ Whatever)
};

#| Unshaped 1D Positional vector (List, Array, Range) whose elements are scalars rather than nested rows.
subset FlatVec1D is export of Positional:D where {
    !($_ ~~ array) && !($_ ~~ CArray) && !($_ ~~ Factorization) && !($_ ~~ ContiguousBuffer)
    && !($_ ~~ VectorBuffer) && !($_ ~~ MatrixBuffer)
    && (!.^can('shape') || .shape[0] ~~ Whatever)
    && (.is-lazy || .elems == 0 || !(.AT-POS(0) ~~ Positional || .AT-POS(0) ~~ Seq))
};

#| Union of all explicit 1D vector representations accepted by Math::Linalg.
subset VectorInput is export of Any:D where {
    $_ ~~ ContiguousVec1D || $_ ~~ VectorBuffer:D || $_ ~~ NativeVec1D || $_ ~~ ShapedVec1D || $_ ~~ FlatVec1D
};

#| Tightly-typed 1D vector return contract: always shaped with concrete non-Mu/Any .of, or a typed Buffer container.
subset TypedVector is export of Any:D where {
    ($_ ~~ array && .of ~~ Numeric && .shape.elems == 1 && !(.shape[0] ~~ Whatever))
    || ($_ ~~ Array && !(.of === Mu) && !(.of === Any) && .shape.elems == 1 && !(.shape[0] ~~ Whatever))
    || $_ ~~ VectorBuffer:D
    || $_ ~~ ContiguousVec1D
};

# --- Explicit 2D Matrix Input & Output Subsets ---

#| Zero-copy or strided 2D CArray[num64] buffer container.
subset ContiguousMat2D is export of ContiguousBuffer:D where { .shape.elems == 2 };

#| Native Raku 2D shaped numeric array (e.g. num64 @[r;c], num32 @[r;c], int64 @[r;c]).
subset NativeMat2D is export of array:D where {
    .of ~~ Numeric && .shape.elems == 2 && !(.shape[0] ~~ Whatever)
};

#| Shaped 2D Positional matrix (e.g. Int @[r;c], Rat @[r;c], Complex @[r;c], or custom 2D shaped Positional).
subset ShapedMat2D is export of Any:D where {
    !($_ ~~ array) && !($_ ~~ CArray) && !($_ ~~ Factorization) && !($_ ~~ ContiguousBuffer)
    && !($_ ~~ MatrixBuffer) && !($_ ~~ VectorBuffer)
    && .^can('shape') && .shape.elems == 2 && !(.shape[0] ~~ Whatever)
};

#| Nested 2D Positional matrix (rows of Positional or finite Seq, e.g. [[1, 2], [3, 4]]).
subset NestedMat2D is export of Positional:D where {
    !($_ ~~ array) && !($_ ~~ CArray) && !($_ ~~ Factorization) && !($_ ~~ ContiguousBuffer)
    && !($_ ~~ MatrixBuffer) && !($_ ~~ VectorBuffer)
    && (!.^can('shape') || .shape[0] ~~ Whatever)
    && !.is-lazy && .elems > 0 && (.AT-POS(0) ~~ Positional || .AT-POS(0) ~~ Seq)
};

#| Union of all explicit 2D matrix representations accepted by Math::Linalg.
subset MatrixInput is export of Any:D where {
    $_ ~~ ContiguousMat2D || $_ ~~ MatrixBuffer:D || $_ ~~ NativeMat2D || $_ ~~ ShapedMat2D || $_ ~~ NestedMat2D
};

#| Tightly-typed 2D matrix return contract: always 2D shaped with concrete non-Mu/Any .of, or a typed Buffer container.
subset TypedMatrix is export of Any:D where {
    ($_ ~~ array && .of ~~ Numeric && .shape.elems == 2 && !(.shape[0] ~~ Whatever))
    || ($_ ~~ Array && !(.of === Mu) && !(.of === Any) && .shape.elems == 2 && !(.shape[0] ~~ Whatever))
    || $_ ~~ MatrixBuffer:D
    || $_ ~~ ContiguousMat2D
};

#| Tightly-typed 1D vector or 2D matrix return contract for rank-polymorphicSeq dispatchers.
subset TypedResult is export of Any:D where {
    $_ ~~ TypedVector || $_ ~~ TypedMatrix
};

# --- Tight Output Type Inference & Shaped Packing Helpers ---

#| Infer the tightest common Raku Numeric type for a non-empty flat sequence of scalars.
sub infer-scalar-type(@flat, Mu :$alg-role = Mu --> Mu) is raw is export(:DEFAULT, :helpers) {
    my \first-type = @flat[0].WHAT;
    if first-type ~~ Allomorph || first-type ~~ Enumeration {
        my Bool $same = True;
        loop (my int $k = 1; $k < @flat.elems; $k = $k + 1) {
            if !(@flat[$k].WHAT<> =:= first-type) { $same = False; last; }
        }
        return-rw first-type if $same;
    }

    my Bool $has-alg     = False;
    my Bool $has-complex = False;
    my Bool $has-num     = False;
    my Bool $has-fatrat  = False;
    my Bool $has-rat     = False;

    loop (my int $i = 0; $i < @flat.elems; $i = $i + 1) {
        my \v = @flat[$i];
        if !($alg-role<> =:= Mu) && v ~~ $alg-role { $has-alg     = True }
        elsif v ~~ Complex                        { $has-complex = True }
        elsif v ~~ Num                            { $has-num     = True }
        elsif v ~~ FatRat                         { $has-fatrat  = True }
        elsif v ~~ Rat                            { $has-rat     = True }
    }

    if    $has-alg     { $alg-role }
    elsif $has-complex { Complex   }
    elsif $has-num     { num64     }
    elsif $has-fatrat  { FatRat    }
    elsif $has-rat     { Rat       }
    else               { Int       }
}

sub coerce-elem(Mu \v, Mu \T, Mu $sample = Mu) {
    return (v ~~ T ?? v !! $sample.alg-coerce(v)) if $sample.defined;
    return v if v ~~ T && !(T<> =:= num64 || T<> =:= num32 || T<> =:= int64);
    return v.Complex if T<> =:= Complex;
    return v.Num     if T<> =:= num64 || T<> =:= num32 || T<> =:= Num;
    return v.FatRat  if T<> =:= FatRat;
    return v.Rat     if T<> =:= Rat;
    v.Int
}

sub alloc-vec-shaped(Mu \T, int $n) {
    return array[num64].new(:shape($n)) if T<> =:= num64;
    return array[num32].new(:shape($n)) if T<> =:= num32;
    return array[int64].new(:shape($n)) if T<> =:= int64;
    Array.^parameterize(T).new(:shape($n))
}

sub alloc-mat-shaped(Mu \T, int $r, int $c) {
    return array[num64].new(:shape($r, $c)) if T<> =:= num64;
    return array[num32].new(:shape($r, $c)) if T<> =:= num32;
    return array[int64].new(:shape($r, $c)) if T<> =:= int64;
    Array.^parameterize(T).new(:shape($r, $c))
}

#| Pack a 1D list of computed values into a tightly-typed 1D shaped Raku array (or VectorBuffer).
sub pack-typed-vec(@vals, Mu :$proto = Mu, Mu :$alg-role = Mu, Mu :$force-of = Mu --> TypedVector) is export(:DEFAULT, :helpers) {
    my int $n = @vals.elems;
    my \T = do if $force-of<> =:= Mu { infer-scalar-type(@vals, :$alg-role) } else { $force-of };
    return $proto.from-linalg-vec(@vals, :of(T)) if $proto ~~ VectorBuffer;

    my $sample = (!($alg-role<> =:= Mu) && T<> =:= $alg-role) ?? @vals.first(* ~~ T) !! Mu;
    my $out = alloc-vec-shaped(T, $n);
    loop (my int $i = 0; $i < $n; $i = $i + 1) {
        $out.ASSIGN-POS($i, coerce-elem(@vals[$i], T, $sample));
    }
    $out
}

#| Pack a 2D row-list of computed values into a tightly-typed 2D shaped Raku array (or MatrixBuffer).
sub pack-typed-mat(@rows, int $r, int $c, Mu :$proto = Mu, Mu :$alg-role = Mu, Mu :$force-of = Mu --> TypedMatrix) is export(:DEFAULT, :helpers) {
    my @flat;
    loop (my int $i = 0; $i < $r; $i = $i + 1) {
        loop (my int $j = 0; $j < $c; $j = $j + 1) {
            @flat.push(@rows[$i][$j]);
        }
    }
    my \T = do if $force-of<> =:= Mu { infer-scalar-type(@flat, :$alg-role) } else { $force-of };
    return $proto.from-linalg-mat(@rows, $r, $c, :of(T)) if $proto ~~ MatrixBuffer;

    my $sample = (!($alg-role<> =:= Mu) && T<> =:= $alg-role) ?? @flat.first(* ~~ T) !! Mu;
    my $out = alloc-mat-shaped(T, $r, $c);
    loop (my int $r0 = 0; $r0 < $r; $r0 = $r0 + 1) {
        loop (my int $c0 = 0; $c0 < $c; $c0 = $c0 + 1) {
            $out.ASSIGN-POS($r0, $c0, coerce-elem(@rows[$r0][$c0], T, $sample));
        }
    }
    $out
}

=begin pod

=head1 AUTHOR

Rafael Alisson Schipiura <rafaelschipiura@gmail.com>

=head1 COPYRIGHT AND LICENSE

Copyright 2026 Rafael Alisson Schipiura

This library is free software; you can redistribute it and/or modify it under the Artistic License 2.0.

=end pod
