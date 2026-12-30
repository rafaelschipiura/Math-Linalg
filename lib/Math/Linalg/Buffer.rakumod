use v6.d;

unit module Math::Linalg::Buffer;

=begin pod

=head1 NAME

Math::Linalg::Buffer - Parametric typed vector/matrix container and zero-copy buffer protocols

=head1 SYNOPSIS

=begin code :lang<raku>

use Math::Linalg::Buffer;

class MyVector[::T = Numeric] does VectorBuffer[T] {
    has T @.data is required;
    method shape(--> List:D) { (@!data.elems,) }
    method AT-POS(Int:D $i --> Any) { @!data[$i] }
    method from-linalg-vec(@values, Mu :$of = Numeric --> Any:D) {
        MyVector.^parameterize($of).new(data => @values)
    }
}

=end code

=head1 DESCRIPTION

C<Math::Linalg::Buffer> defines the container and decomposition roles shared across C<Math::Linalg> and downstream ecosystem modules such as C<Data::Core>:

=item C<Factorization> — common solver and shape contract implemented by C<LU>, C<Cholesky>, C<QR>, C<SVD>, and C<Eigen>.
=item C<VectorBuffer[::T]> — parametric 1D container protocol preserving container family and element type C<T> across exact and fast operations.
=item C<MatrixBuffer[::T]> — parametric 2D container protocol preserving container family, element type C<T>, and structural symmetry metadata.
=item C<ContiguousBuffer> — column-major C<CArray[num64]> zero-copy execution protocol for BLAS and LAPACK kernels.

=head1 ROLES

=end pod

use NativeCall;

#| Marker and solver contract role for reusable matrix decompositions (LU, Cholesky, QR, SVD, Eigen).
role Factorization is export { # UNCOVERABLE
    #| Dimensions ($m, $n) of the decomposed matrix.
    method shape(--> List:D) { ... } # UNCOVERABLE

    #| Solve linear or least-squares system A * x = b using the precomputed decomposition.
    method solve($rhs, | --> Any:D) { ... } # UNCOVERABLE
}

#| Parametric 1D typed vector container protocol preserving container family across exact and fast operations.
role VectorBuffer[::T = Numeric] is export { # UNCOVERABLE
    #| Element type constraint carried by this vector container.
    method of(--> Mu) { T }

    #| Shape tuple ($n,) for this 1D vector.
    method shape(--> List:D) { ... } # UNCOVERABLE

    #| Element at 0-based index $i.
    method AT-POS(Int:D $i --> Any) { ... } # UNCOVERABLE

    #| Construct a new 1D vector of the same container family with computed @values and tight element type :$of.
    method from-linalg-vec(@values, Mu :$of = Numeric --> Any:D) { ... } # UNCOVERABLE
}

#| Parametric 2D typed matrix container protocol preserving container family across exact and fast operations.
role MatrixBuffer[::T = Numeric] is export { # UNCOVERABLE
    #| Element type constraint carried by this matrix container.
    method of(--> Mu) { T }

    #| Shape tuple ($rows, $cols) for this 2D matrix.
    method shape(--> List:D) { ... } # UNCOVERABLE

    #| Element at 0-based ($row, $col).
    method AT-POS(Int:D $r, Int:D $c --> Any) { ... } # UNCOVERABLE

    #| True when this matrix statically guarantees real symmetry or complex Hermitian structure.
    method is-hermitian(--> Bool:D) { False }

    #| Construct a new 2D matrix of the same container family with computed @rows ($r x $c) and tight element type :$of.
    method from-linalg-mat(@rows, Int:D $r, Int:D $c, Mu :$of = Numeric --> Any:D) { ... } # UNCOVERABLE
}

#| Column-major contiguous num64 buffer protocol for zero-copy BLAS/LAPACK execution.
#| Containers with row-major (:order<C>), strided-view, or nullable-bitmask storage may compose this
#| role and return False from is-f-contiguous when zero-copy Fortran-contiguous access is unavailable.
role ContiguousBuffer is export { # UNCOVERABLE
    #| Underlying contiguous CArray[num64] storage (never mutated by read-only Math::Linalg operations).
    method linalg-carray(--> CArray[num64]) { ... } # UNCOVERABLE

    #| Shape tuple: ($n,) for 1D vector or ($rows, $cols) for 2D matrix.
    method shape(--> List:D) { ... } # UNCOVERABLE

    #| True when linalg-carray is 0-offset, unit-stride, column-major ('F'), and free of masked NAs.
    method is-f-contiguous(--> Bool:D) { True }

    #| Construct a new instance of the same container family from a freshly allocated column-major CArray[num64] and shape.
    method from-linalg-carray(CArray[num64] $data, List:D $shape --> Any:D) { ... } # UNCOVERABLE
}

=begin pod

=head1 AUTHOR

Rafael Alisson Schipiura <rafaelschipiura@gmail.com>

=head1 COPYRIGHT AND LICENSE

Copyright 2026 Rafael Alisson Schipiura

This library is free software; you can redistribute it and/or modify it under the Artistic License 2.0.

=end pod
