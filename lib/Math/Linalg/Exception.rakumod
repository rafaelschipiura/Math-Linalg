use v6.d;

unit module Math::Linalg::Exception;

#| Base exception role for all Math::Linalg errors.
role X::Math::Linalg is Exception is export {}

#| Thrown when vector/matrix dimensions are incompatible for an operation.
class X::Math::Linalg::DimensionMismatch does X::Math::Linalg is export {
    has Str:D $.operation is required;
    has Str:D $.expected  is required;
    has Str:D $.got       is required;
    method message(--> Str:D) {
        "Dimension mismatch in $!operation: expected $!expected, got $!got"
    }
}

#| Thrown when a matrix is singular or numerically rank-deficient.
class X::Math::Linalg::Singular does X::Math::Linalg is export {
    has Str:D $.operation is required;
    has Int:D $.info = 0;
    method message(--> Str:D) {
        "Singular matrix in $!operation (info=$!info)"
    }
}

#| Thrown when Cholesky or SPD operation receives a non-positive-definite matrix.
class X::Math::Linalg::NotPositiveDefinite does X::Math::Linalg is export {
    has Str:D $.operation = 'cholesky';
    has Int:D $.leading-minor = 0;
    method message(--> Str:D) {
        "Matrix is not positive-definite in $!operation (leading minor $!leading-minor)"
    }
}

#| Thrown when eigh receives a non-symmetric matrix.
class X::Math::Linalg::NotSymmetric does X::Math::Linalg is export {
    has Str:D $.operation = 'eigh';
    has Num:D $.max-diff  = 0e0;
    method message(--> Str:D) {
        "Matrix is not symmetric in $!operation (max |A[i,j] - A[j,i]| = $!max-diff)"
    }
}

#| Thrown when an input container is empty, ragged, or of an unsupported shape/type.
class X::Math::Linalg::InvalidArgument does X::Math::Linalg is export {
    has Str:D $.operation is required;
    has Str:D $.reason    is required;
    method message(--> Str:D) {
        "Invalid argument in $!operation: $!reason"
    }
}
