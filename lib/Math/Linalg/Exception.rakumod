use v6.d;

unit module Math::Linalg::Exception;

=begin pod

=head1 NAME

Math::Linalg::Exception - Structured exception hierarchy for Math::Linalg

=head1 SYNOPSIS

=begin code :lang<raku>

use Math::Linalg;
use Math::Linalg::Exception;

{
    solve([[1, 2], [2, 4]], [1, 3]);
    CATCH {
        when X::Math::Linalg::Singular {
            note "Singular system in {.operation} (pivot {.info})";
        }
    }
}

=end code

=head1 DESCRIPTION

All domain errors raised by C<Math::Linalg> compose the C<X::Math::Linalg> role (which does Raku's standard C<Exception> role), enabling fine-grained C<CATCH> blocks by mathematical failure mode as well as catch-all handling via C<when X::Math::Linalg>.

=head1 EXCEPTIONS

=end pod

#| Base exception role for all Math::Linalg errors.
role X::Math::Linalg is Exception is export {}

#| Thrown when vector or matrix dimensions are incompatible for an operation.
class X::Math::Linalg::DimensionMismatch does X::Math::Linalg is export {
    #| Name of the linear algebra operation that detected the dimension mismatch.
    has Str:D $.operation is required;
    #| Human-readable description of the required dimension or shape relationship.
    has Str:D $.expected  is required;
    #| Human-readable description of the actual dimensions received.
    has Str:D $.got       is required;

    #| Format diagnostic exception message.
    method message(--> Str:D) {
        "Dimension mismatch in $!operation: expected $!expected, got $!got"
    }
}

#| Thrown when a matrix is exactly singular or numerically rank-deficient within $*TOLERANCE.
class X::Math::Linalg::Singular does X::Math::Linalg is export {
    #| Name of the solver or inversion operation encountering singularity.
    has Str:D $.operation is required;
    #| 1-based index of the zero or rank-deficient pivot (matching LAPACK INFO convention).
    has Int:D $.info = 0;

    #| Format diagnostic exception message.
    method message(--> Str:D) {
        "Singular matrix in $!operation (info=$!info)"
    }
}

#| Thrown when cholesky receives a matrix that is not symmetric/Hermitian positive-definite.
class X::Math::Linalg::NotPositiveDefinite does X::Math::Linalg is export {
    #| Name of the positive-definite operation (defaults to 'cholesky').
    has Str:D $.operation = 'cholesky';
    #| 1-based order of the leading minor that failed positive-definiteness (LAPACK DPOTRF/ZPOTRF INFO).
    has Int:D $.leading-minor = 0;

    #| Format diagnostic exception message.
    method message(--> Str:D) {
        "Matrix is not positive-definite in $!operation (leading minor $!leading-minor)"
    }
}

#| Thrown when eigh receives a matrix violating A[i,j] == conj(A[j,i]) beyond tolerance.
class X::Math::Linalg::NotSymmetric does X::Math::Linalg is export {
    #| Name of the symmetric/Hermitian operation (defaults to 'eigh').
    has Str:D $.operation = 'eigh';
    #| Maximum observed symmetry or Hermiticity deviation max |A[i,j] - conj(A[j,i])|.
    has Num:D $.max-diff  = 0e0;

    #| Format diagnostic exception message.
    method message(--> Str:D) {
        "Matrix is not symmetric in $!operation (max |A[i,j] - A[j,i]| = $!max-diff)"
    }
}

#| Thrown when an input container is empty, lazy/infinite, ragged, NA-containing, or non-numeric.
class X::Math::Linalg::InvalidArgument does X::Math::Linalg is export {
    #| Name of the operation rejecting the invalid argument.
    has Str:D $.operation is required;
    #| Specific explanation of why the argument is invalid and how to remediate it.
    has Str:D $.reason    is required;

    #| Format diagnostic exception message.
    method message(--> Str:D) {
        "Invalid argument in $!operation: $!reason"
    }
}

=begin pod

=head1 AUTHOR

Rafael Alisson Schipiura <rafaelschipiura@gmail.com>

=head1 COPYRIGHT AND LICENSE

Copyright 2026 Rafael Alisson Schipiura

This library is free software; you can redistribute it and/or modify it under the Artistic License 2.0.

=end pod
