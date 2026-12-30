use v6.d;

unit module Math::Linalg;

use NativeCall;
use Math::Linalg::Buffer ();
use Math::Linalg::Types :helpers;
use Math::Linalg::Exact :helpers;
use Math::Linalg::Exception;
use Math::Linalg::Kernel;
use Math::Linalg::Decomp ();

#| Marker and solver contract role for reusable matrix decompositions.
our constant Factorization    is export = Math::Linalg::Buffer::Factorization;
#| Parametric 1D typed vector container protocol.
our constant VectorBuffer     is export = Math::Linalg::Buffer::VectorBuffer;
#| Parametric 2D typed matrix container protocol.
our constant MatrixBuffer     is export = Math::Linalg::Buffer::MatrixBuffer;
#| Zero-copy column-major CArray[num64] container protocol.
our constant ContiguousBuffer is export = Math::Linalg::Buffer::ContiguousBuffer;
#| Extensible algebraic scalar role for Symbolic and Autograd Dual numbers.
our constant AlgebraicScalar  is export = Math::Linalg::Exact::AlgebraicScalar;

#| Strictly positive integer dimension (n >= 1).
our constant PositiveInt     is export = Math::Linalg::Types::PositiveInt;
#| Supported scalar type objects for typed constructors (:of).
our constant ScalarType      is export = Math::Linalg::Types::ScalarType;
#| 1D ContiguousBuffer vector subset.
our constant ContiguousVec1D is export = Math::Linalg::Types::ContiguousVec1D;
#| 1D native numeric array subset.
our constant NativeVec1D     is export = Math::Linalg::Types::NativeVec1D;
#| 1D shaped Array subset.
our constant ShapedVec1D     is export = Math::Linalg::Types::ShapedVec1D;
#| 1D flat Positional vector subset.
our constant FlatVec1D       is export = Math::Linalg::Types::FlatVec1D;
#| Union subset of accepted 1D vector inputs.
our constant VectorInput     is export = Math::Linalg::Types::VectorInput;
#| Tightly-typed 1D shaped vector output subset.
our constant TypedVector     is export = Math::Linalg::Types::TypedVector;
#| 2D ContiguousBuffer matrix subset.
our constant ContiguousMat2D is export = Math::Linalg::Types::ContiguousMat2D;
#| 2D native shaped numeric matrix subset.
our constant NativeMat2D     is export = Math::Linalg::Types::NativeMat2D;
#| 2D shaped Positional matrix subset.
our constant ShapedMat2D     is export = Math::Linalg::Types::ShapedMat2D;
#| 2D nested Positional matrix subset.
our constant NestedMat2D     is export = Math::Linalg::Types::NestedMat2D;
#| Union subset of accepted 2D matrix inputs.
our constant MatrixInput     is export = Math::Linalg::Types::MatrixInput;
#| Tightly-typed 2D shaped matrix output subset.
our constant TypedMatrix     is export = Math::Linalg::Types::TypedMatrix;

#| Reusable partial-pivoting LU factorization P * A = L * U.
our constant LU       is export = Math::Linalg::Decomp::LU;
#| Reusable Cholesky factorization A = L * L^H.
our constant Cholesky is export = Math::Linalg::Decomp::Cholesky;
#| Reusable reduced QR factorization A = Q * R.
our constant QR       is export = Math::Linalg::Decomp::QR;
#| Reusable thin Singular Value Decomposition A = U * diag(S) * Vt.
our constant SVD      is export = Math::Linalg::Decomp::SVD;
#| Reusable Symmetric / Hermitian eigendecomposition A = V * diag(values) * V^H.
our constant Eigen    is export = Math::Linalg::Decomp::Eigen;

# Process-wide dynamic variable $*FAST-MATH (mirrors Raku Core's PROCESS::<$TOLERANCE>)
PROCESS::<$FAST-MATH> := my Bool $ = False
    unless PROCESS::<$FAST-MATH>:exists;

#| Dimension-polymorphic multiplicative identity for matrix/linear operations ([mm] () === Identity).
class IdentityMatrix is export {
    method gist(--> Str:D) { 'Identity' }
    method Str(--> Str:D)  { 'Identity' }
    method raku(--> Str:D) { 'Identity' }

    #| Materialize a concrete n x n typed shaped identity matrix (Int @[n;n] by default, or :of(T) / :fast).
    method of-size(PositiveInt $n, ScalarType :$of = Int, Bool :$fast = False --> TypedMatrix) {
        eye($n, :$of, :$fast)
    }
}

#| Singleton dimension-polymorphic multiplicative identity element for matrix operations.
our constant Identity is export = IdentityMatrix.new;

#| Construct a concrete n x n typed shaped identity matrix (Array[Int] by default; :of(T) or array[num64] when :fast).
proto sub eye(|) is export {*}
multi sub eye(PositiveInt $n, ScalarType :$of = Int, Bool :$fast = False --> TypedMatrix) {
    my \T = do if ($fast || $*FAST-MATH) && $of === Int { num64 } else { $of };
    my @rows = (^$n).map(-> $i { [(^$n).map(-> $j { $i == $j ?? 1 !! 0 })] });
    pack-typed-mat(@rows, $n, $n, :force-of(T))
}

#| Execute &block with dynamic $*FAST-MATH = True (opting into native BLAS/LAPACK SIMD).
proto sub fast(|) is export {*}
multi sub fast(&block) {
    my $*FAST-MATH = True;
    &block()
}

# --- Finite Seq materialization helpers for explicit Seq:D multi candidates ---

sub reify-seq(Seq:D $s, Str:D $op --> Positional:D) {
    X::Math::Linalg::InvalidArgument.new(
        operation => $op,
        reason    => 'Cannot operate on a lazy/infinite Iterable',
    ).throw if $s.is-lazy;
    my $cached = $s.cache;
    X::Math::Linalg::InvalidArgument.new(
        operation => $op,
        reason    => 'Input Seq must be non-empty',
    ).throw if $cached.elems == 0;
    if $cached.AT-POS(0) ~~ Seq {
        return [ (^$cached.elems).map(-> $i {
            my $r = $cached.AT-POS($i);
            X::Math::Linalg::InvalidArgument.new(
                operation => $op,
                reason    => "Cannot operate on a lazy/infinite row at index $i",
            ).throw if $r ~~ Iterable && $r.is-lazy;
            $r ~~ Seq ?? $r.cache !! $r
        }) ];
    }
    $cached
}

# --- Scalar & container inspection helpers ---

sub scan-vec-flags(VectorInput \v --> List:D) {
    return (True, False) if v ~~ ContiguousVec1D;
    if v ~~ NativeVec1D {
        my \T = v.of;
        return (so (T =:= num64 || T =:= num32), False);
    }
    if v.^can('of') {
        my \T = v.of;
        return (True, False) if T =:= num64 || T =:= num32 || T =:= Num;
        return (False, True) if T =:= Complex;
    }
    return (False, False) if !(v ~~ VectorBuffer) && v.is-lazy;
    my int $n = v ~~ VectorBuffer ?? v.shape[0].Int !! v.elems;
    my Bool ($fl, $cx) = (False, False);
    loop (my int $i = 0; $i < $n; $i = $i + 1) {
        my \e = v.AT-POS($i);
        next unless e.defined;
        $fl = True if e ~~ Num;
        $cx = True if e ~~ Complex;
    }
    ($fl, $cx)
}

sub scan-mat-flags(MatrixInput \m --> List:D) {
    return (True, False) if m ~~ ContiguousMat2D;
    if m ~~ NativeMat2D {
        my \T = m.of;
        return (so (T =:= num64 || T =:= num32), False);
    }
    if m.^can('of') {
        my \T = m.of;
        return (True, False) if T =:= num64 || T =:= num32 || T =:= Num;
        return (False, True) if T =:= Complex;
    }
    my Bool ($fl, $cx) = (False, False);
    if m ~~ MatrixBuffer || m ~~ ShapedMat2D {
        my @s = m.shape;
        my int ($r, $c) = (@s[0].Int, @s[1].Int);
        loop (my int $i = 0; $i < $r; $i = $i + 1) {
            loop (my int $j = 0; $j < $c; $j = $j + 1) {
                my \e = m.AT-POS($i, $j);
                next unless e.defined;
                $fl = True if e ~~ Num;
                $cx = True if e ~~ Complex;
            }
        }
        return ($fl, $cx);
    }
    my int $rows = m.elems;
    loop (my int $i = 0; $i < $rows; $i = $i + 1) {
        my $rw = m.AT-POS($i);
        next unless ($rw ~~ Positional || $rw ~~ Seq) && !$rw.is-lazy;
        my $r = $rw ~~ Positional ?? $rw !! $rw.cache;
        loop (my int $j = 0; $j < $r.elems; $j = $j + 1) {
            my \e = $r.AT-POS($j);
            next unless e.defined;
            $fl = True if e ~~ Num;
            $cx = True if e ~~ Complex;
        }
    }
    ($fl, $cx)
}

sub coerce-num64(Mu \val, Str:D $op --> num64) {
    if !val.defined {
        X::Math::Linalg::InvalidArgument.new(
            operation => $op,
            reason    => 'Undefined/NA element encountered; impute or drop missing values first',
        ).throw;
    }
    return (val ?? 1e0 !! 0e0) if val ~~ Bool;
    if val !~~ Numeric {
        X::Math::Linalg::InvalidArgument.new(
            operation => $op,
            reason    => "Non-numeric element of type {val.^name}; encode nominal data first",
        ).throw;
    }
    val.Num
}

sub coerce-complex(Mu \val, Str:D $op --> Complex:D) {
    X::Math::Linalg::InvalidArgument.new(operation => $op, reason => 'Undefined/NA element encountered; impute or drop missing values first').throw
        if !val.defined;
    return Complex.new(val ?? 1e0 !! 0e0, 0e0) if val ~~ Bool;
    X::Math::Linalg::InvalidArgument.new(operation => $op, reason => "Non-numeric element of type {val.^name}; encode nominal data first").throw
        if val !~~ Numeric;
    val.Complex
}

sub extract-vec(VectorInput \v, Str:D $op) {
    if v ~~ ContiguousVec1D {
        my int $len = v.shape[0].Int;
        X::Math::Linalg::InvalidArgument.new(operation => $op, reason => 'Vector must be non-empty').throw if $len <= 0;
        return (v.linalg-carray, $len, False, v) if v.is-f-contiguous;
        my $ca = CArray[num64].allocate($len);
        loop (my int $i = 0; $i < $len; $i = $i + 1) { $ca[$i] = coerce-num64(v.AT-POS($i), $op) }
        return ($ca, $len, True, v);
    }
    if !(v ~~ VectorBuffer) && v.is-lazy {
        X::Math::Linalg::InvalidArgument.new(operation => $op, reason => 'Cannot operate on a lazy/infinite Iterable').throw;
    }
    my int $n = v ~~ VectorBuffer ?? v.shape[0].Int !! v.elems;
    X::Math::Linalg::InvalidArgument.new(operation => $op, reason => 'Vector must be non-empty').throw if $n <= 0;
    my $ca = CArray[num64].allocate($n);
    loop (my int $i = 0; $i < $n; $i = $i + 1) { $ca[$i] = coerce-num64(v.AT-POS($i), $op) }
    ($ca, $n, True, v ~~ VectorBuffer ?? v !! Mu)
}

sub extract-cvec(VectorInput \v, Str:D $op) {
    X::Math::Linalg::InvalidArgument.new(operation => $op, reason => 'Cannot operate on a lazy/infinite Iterable').throw
        if !(v ~~ VectorBuffer || v ~~ ContiguousVec1D) && v.is-lazy;
    my int $n = v ~~ VectorBuffer || v ~~ ContiguousVec1D ?? v.shape[0].Int !! v.elems;
    X::Math::Linalg::InvalidArgument.new(operation => $op, reason => 'Vector must be non-empty').throw if $n <= 0;
    my $cz = CArray[num64].allocate(2 * $n);
    loop (my int $i = 0; $i < $n; $i = $i + 1) {
        my Complex $z = coerce-complex(v.AT-POS($i), $op);
        $cz[2 * $i]     = $z.re;
        $cz[2 * $i + 1] = $z.im;
    }
    ($cz, $n, v ~~ VectorBuffer ?? v !! Mu)
}

sub extract-mat(MatrixInput \m, Str:D $op) {
    if m ~~ ContiguousMat2D {
        my @s = m.shape;
        my int ($r, $c) = (@s[0].Int, @s[1].Int);
        X::Math::Linalg::InvalidArgument.new(operation => $op, reason => 'Matrix must be non-empty').throw if $r <= 0 || $c <= 0;
        return (m.linalg-carray, $r, $c, False, m) if m.is-f-contiguous;
        my $ca = CArray[num64].allocate($r * $c);
        loop (my int $j = 0; $j < $c; $j = $j + 1) {
            my int $off = $j * $r;
            loop (my int $i = 0; $i < $r; $i = $i + 1) { $ca[$off + $i] = coerce-num64(m.AT-POS($i, $j), $op) }
        }
        return ($ca, $r, $c, True, m);
    }

    my int $rows = 0;
    my int $cols = 0;
    my $ca;
    if m ~~ MatrixBuffer || m ~~ NativeMat2D || m ~~ ShapedMat2D {
        my @s = m.shape;
        ($rows, $cols) = (@s[0].Int, @s[1].Int);
        X::Math::Linalg::InvalidArgument.new(operation => $op, reason => 'Matrix must be non-empty').throw if $rows <= 0 || $cols <= 0;
        $ca = CArray[num64].allocate($rows * $cols);
        loop (my int $j = 0; $j < $cols; $j = $j + 1) {
            my int $off = $j * $rows;
            loop (my int $i = 0; $i < $rows; $i = $i + 1) { $ca[$off + $i] = coerce-num64(m.AT-POS($i, $j), $op) }
        }
    }
    else {
        $rows = m.elems;
        my $f0 = m.AT-POS(0);
        X::Math::Linalg::InvalidArgument.new(operation => $op, reason => 'Cannot operate on a lazy/infinite row at index 0').throw if $f0.is-lazy;
        my $first = $f0 ~~ Positional ?? $f0 !! $f0.cache;
        $cols = $first.elems;
        X::Math::Linalg::InvalidArgument.new(operation => $op, reason => 'Matrix must have at least 1 column').throw if $cols <= 0;
        $ca = CArray[num64].allocate($rows * $cols);
        loop (my int $i = 0; $i < $rows; $i = $i + 1) {
            my $raw-r = m.AT-POS($i);
            X::Math::Linalg::InvalidArgument.new(operation => $op, reason => "Ragged matrix at row $i: expected Positional row").throw
                if !($raw-r ~~ Positional || $raw-r ~~ Seq);
            X::Math::Linalg::InvalidArgument.new(operation => $op, reason => "Cannot operate on a lazy/infinite row at index $i").throw if $raw-r.is-lazy;
            my $row = $raw-r ~~ Positional ?? $raw-r !! $raw-r.cache;
            if $row.elems != $cols {
                X::Math::Linalg::InvalidArgument.new(operation => $op, reason => "Ragged matrix at row $i: expected $cols columns").throw;
            }
            loop (my int $j = 0; $j < $cols; $j = $j + 1) { $ca[$j * $rows + $i] = coerce-num64($row.AT-POS($j), $op) }
        }
    }
    ($ca, $rows, $cols, True, m ~~ MatrixBuffer ?? m !! Mu)
}

sub extract-cmat(MatrixInput \m, Str:D $op) {
    my (@rows, int $r, int $c, $, $proto) := extract-exact-mat(m, $op);
    my $cz = CArray[num64].allocate(2 * $r * $c);
    loop (my int $j = 0; $j < $c; $j = $j + 1) {
        loop (my int $i = 0; $i < $r; $i = $i + 1) {
            my Complex $z = coerce-complex(@rows[$i][$j], $op);
            my int $idx = 2 * ($j * $r + $i);
            $cz[$idx]     = $z.re;
            $cz[$idx + 1] = $z.im;
        }
    }
    ($cz, $r, $c, $proto)
}

sub wrap-vec(CArray[num64] $ca, int $n, Mu $proto = Mu --> TypedVector) {
    return $proto.from-linalg-carray($ca, ($n,)) if $proto ~~ ContiguousVec1D;
    return $proto.from-linalg-vec((^$n).map({ $ca[$_].Num }), :of(num64)) if $proto ~~ VectorBuffer;
    my $out = array[num64].new(:shape($n));
    loop (my int $i = 0; $i < $n; $i = $i + 1) { $out.ASSIGN-POS($i, $ca[$i]) }
    $out
}

sub wrap-cvec(CArray[num64] $cz, int $n, Mu $proto = Mu --> TypedVector) {
    my @vals = (^$n).map(-> $i { Complex.new($cz[2 * $i], $cz[2 * $i + 1]) });
    return $proto.from-linalg-vec(@vals, :of(Complex)) if $proto ~~ VectorBuffer;
    pack-typed-vec(@vals, :force-of(Complex))
}

sub wrap-mat(CArray[num64] $ca, int $rows, int $cols, Mu $proto = Mu --> TypedMatrix) {
    return $proto.from-linalg-carray($ca, ($rows, $cols)) if $proto ~~ ContiguousMat2D;
    if $proto ~~ MatrixBuffer {
        my @r = (^$rows).map(-> $i { [(^$cols).map(-> $j { $ca[$j * $rows + $i].Num })] });
        return $proto.from-linalg-mat(@r, $rows, $cols, :of(num64));
    }
    my $out = array[num64].new(:shape($rows, $cols));
    loop (my int $j = 0; $j < $cols; $j = $j + 1) {
        my int $off = $j * $rows;
        loop (my int $i = 0; $i < $rows; $i = $i + 1) { $out.ASSIGN-POS($i, $j, $ca[$off + $i]) }
    }
    $out
}

sub wrap-cmat(CArray[num64] $cz, int $rows, int $cols, Mu $proto = Mu --> TypedMatrix) {
    my @r = (^$rows).map(-> $i {
        [(^$cols).map(-> $j {
            my int $idx = 2 * ($j * $rows + $i);
            Complex.new($cz[$idx], $cz[$idx + 1])
        })]
    });
    return $proto.from-linalg-mat(@r, $rows, $cols, :of(Complex)) if $proto ~~ MatrixBuffer;
    pack-typed-mat(@r, $rows, $cols, :force-of(Complex))
}

sub require-square(int $m, int $n, Str:D $op) {
    X::Math::Linalg::DimensionMismatch.new(
        operation => $op,
        expected  => 'square (n x n)',
        got       => "($m x $n)",
    ).throw if $m != $n;
}

sub normalize-mat-copy(MatrixInput \M, Str:D $op, Bool $fast --> TypedMatrix) {
    my ($fl, $cx) = scan-mat-flags(M);
    if !($fast || $*FAST-MATH || $fl) {
        my (@rows, int $r, int $c, $, $proto) := extract-exact-mat(M, $op, :!narrow);
        return wrap-exact-mat(@rows, $r, $c, $proto);
    }
    if $cx {
        my ($cz, int $r, int $c, $proto) = extract-cmat(M, $op);
        return wrap-cmat($cz, $r, $c, $proto);
    }
    my ($cm, int $r, int $c, Bool $own, $proto) = extract-mat(M, $op);
    wrap-mat($own ?? $cm !! clone-carray($cm, $r * $c), $r, $c, $proto)
}

# --- Extensible Explicitly-Typed Multi-Dispatch Public API ---

#| Return the active linear algebra backend name ('openblas-lapack', 'blas-lapack', or 'pure-raku').
proto sub linalg-backend(|) is export {*}
multi sub linalg-backend(--> Str:D) {
    $*LINALG-BACKEND.name
}

#| Conjugate-linear inner product sum(conj(a_i) * b_i) of two 1D vectors.
proto sub dot(|) is export {*}
multi sub dot(--> Failure:D) { X::Cannot::Empty.new(:action<dot>, :what<list>).Failure }
multi sub dot(Seq:D $a, VectorInput \b, Bool :$fast = False --> Numeric:D) { dot(reify-seq($a, 'dot'), b, :$fast) }
multi sub dot(VectorInput \a, Seq:D $b, Bool :$fast = False --> Numeric:D) { dot(a, reify-seq($b, 'dot'), :$fast) }
multi sub dot(Seq:D $a, Seq:D $b, Bool :$fast = False --> Numeric:D)       { dot(reify-seq($a, 'dot'), reify-seq($b, 'dot'), :$fast) }
multi sub dot(VectorInput \a, VectorInput \b, Bool :$fast = False --> Numeric:D) {
    my ($fla, $cxa) = scan-vec-flags(a);
    my ($flb, $cxb) = scan-vec-flags(b);
    if !($fast || $*FAST-MATH || $fla || $flb) {
        return exact-dot(a, b);
    }
    if $cxa || $cxb {
        my ($za, int $na) = extract-cvec(a, 'dot');
        my ($zb, int $nb) = extract-cvec(b, 'dot');
        X::Math::Linalg::DimensionMismatch.new(operation => 'dot', expected => "$na", got => "$nb").throw if $na != $nb;
        return $*LINALG-BACKEND.zdotc($za, $zb, $na);
    }
    my ($ca, int $na) = extract-vec(a, 'dot');
    my ($cb, int $nb) = extract-vec(b, 'dot');
    X::Math::Linalg::DimensionMismatch.new(operation => 'dot', expected => "$na", got => "$nb").throw if $na != $nb;
    $*LINALG-BACKEND.dot($ca, $cb, $na).Num
}

#| Vector p-norm (default :ord(2) Euclidean/Hermitian norm -> Num:D; exact Int/Rat on :ord(1) and :ord(Inf)).
proto sub norm(|) is export {*}
multi sub norm(Seq:D $a, Real:D :$ord = 2, Bool :$fast = False --> Real:D) { norm(reify-seq($a, 'norm'), :$ord, :$fast) }
multi sub norm(VectorInput \a, Real:D :$ord = 2, Bool :$fast = False --> Real:D) {
    X::Math::Linalg::InvalidArgument.new(operation => 'norm', reason => "Norm order must be positive, got $ord").throw
        if $ord <= 0;
    my ($fl, $cx) = scan-vec-flags(a);
    if $ord == 2 {
        if $cx {
            my ($cz, int $n) = extract-cvec(a, 'norm');
            return $*LINALG-BACKEND.dznrm2($cz, $n).Num;
        }
        my ($ca, int $n) = extract-vec(a, 'norm');
        return $*LINALG-BACKEND.norm2($ca, $n).Num;
    }
    my (@va, $, $) := extract-exact-vec(a, 'norm');
    if ($ord == 1 || $ord == Inf) && !($fast || $*FAST-MATH || $fl || $cx) {
        return $ord == 1 ?? ([+] @va.map(*.abs)) !! @va.map(*.abs).max;
    }
    return ([+] @va.map(*.abs.Num)).Num if $ord == 1;
    return @va.map(*.abs.Num).max.Num   if $ord == Inf;
    (([+] @va.map({ $_.abs.Num ** $ord.Num })) ** (1e0 / $ord.Num)).Num
}

#| Matrix-vector product A * x returning tightly-typed TypedVector.
proto sub matvec(|) is export {*}
multi sub matvec(Seq:D $A, VectorInput \x, Bool :$fast = False --> TypedVector) { matvec(reify-seq($A, 'matvec'), x, :$fast) }
multi sub matvec(MatrixInput \A, Seq:D $x, Bool :$fast = False --> TypedVector) { matvec(A, reify-seq($x, 'matvec'), :$fast) }
multi sub matvec(Seq:D $A, Seq:D $x, Bool :$fast = False --> TypedVector)       { matvec(reify-seq($A, 'matvec'), reify-seq($x, 'matvec'), :$fast) }
multi sub matvec(Cholesky:D $C, VectorInput \x, Bool :$fast = False --> TypedVector) { matvec($C.L, x, :$fast) }
multi sub matvec(IdentityMatrix:D $, Seq:D $x, Bool :$fast = False --> TypedVector) { matvec(Identity, reify-seq($x, 'matvec'), :$fast) }
multi sub matvec(IdentityMatrix:D $, VectorInput \x, Bool :$fast = False --> TypedVector) {
    my ($fl, $cx) = scan-vec-flags(x);
    if !($fast || $*FAST-MATH || $fl) {
        my (@vx, $, $proto) := extract-exact-vec(x, 'matvec', :!narrow);
        return wrap-exact-vec(@vx, $proto);
    }
    if $cx {
        my ($cz, int $nx, $proto) = extract-cvec(x, 'matvec');
        return wrap-cvec($cz, $nx, $proto);
    }
    my ($cx-arr, int $nx, Bool $own, $proto) = extract-vec(x, 'matvec');
    wrap-vec($own ?? $cx-arr !! clone-carray($cx-arr, $nx), $nx, $proto)
}
multi sub matvec(MatrixInput \A, VectorInput \x, Bool :$fast = False --> TypedVector) {
    my ($fla, $cxa) = scan-mat-flags(A);
    my ($flx, $cxx) = scan-vec-flags(x);
    if !($fast || $*FAST-MATH || $fla || $flx) {
        return exact-matvec(A, x);
    }
    if $cxa || $cxx {
        my ($za, int $m, int $n) = extract-cmat(A, 'matvec');
        my ($zx, int $nx, $vx-proto) = extract-cvec(x, 'matvec');
        X::Math::Linalg::DimensionMismatch.new(
            operation => 'matvec', expected => "($m x $n) * ($n)", got => "($m x $n) * ($nx)",
        ).throw if $n != $nx;
        my $zy = CArray[num64].allocate(2 * $m);
        $*LINALG-BACKEND.zgemv($m, $n, $za, $zx, $zy);
        return wrap-cvec($zy, $m, $vx-proto);
    }
    my ($ca, int $m, int $n) = extract-mat(A, 'matvec');
    my ($cx, int $nx, $, $vx-proto) = extract-vec(x, 'matvec');
    X::Math::Linalg::DimensionMismatch.new(
        operation => 'matvec', expected => "($m x $n) * ($n)", got => "($m x $n) * ($nx)",
    ).throw if $n != $nx;
    my $cy = CArray[num64].allocate($m);
    $*LINALG-BACKEND.gemv($m, $n, 1e0, $ca, $cx, 0e0, $cy);
    wrap-vec($cy, $m, $vx-proto)
}

#| Matrix-matrix product A * B returning tightly-typed TypedMatrix (or Identity on 0-arg monoid unit).
proto sub matmul(|) is export {*}
multi sub matmul(--> IdentityMatrix:D) { Identity }
multi sub matmul(IdentityMatrix:D $ --> IdentityMatrix:D) { Identity }
multi sub matmul(Cholesky:D $C, Bool :$fast = False --> TypedMatrix) { normalize-mat-copy($C.L, 'matmul', $fast) }
multi sub matmul(MatrixInput \A, Bool :$fast = False --> TypedMatrix) { normalize-mat-copy(A, 'matmul', $fast) }
multi sub matmul(IdentityMatrix:D $, IdentityMatrix:D $, Bool :$fast = False --> IdentityMatrix:D) { Identity }
multi sub matmul(IdentityMatrix:D $, MatrixInput \B, Bool :$fast = False --> TypedMatrix) { normalize-mat-copy(B, 'matmul', $fast) }
multi sub matmul(MatrixInput \A, IdentityMatrix:D $, Bool :$fast = False --> TypedMatrix) { normalize-mat-copy(A, 'matmul', $fast) }
multi sub matmul(IdentityMatrix:D $, Cholesky:D $B, Bool :$fast = False --> TypedMatrix) { normalize-mat-copy($B.L, 'matmul', $fast) }
multi sub matmul(Cholesky:D $A, IdentityMatrix:D $, Bool :$fast = False --> TypedMatrix) { normalize-mat-copy($A.L, 'matmul', $fast) }
multi sub matmul(Cholesky:D $A, MatrixInput \B, Bool :$fast = False --> TypedMatrix) { matmul($A.L, B, :$fast) }
multi sub matmul(MatrixInput \A, Cholesky:D $B, Bool :$fast = False --> TypedMatrix) { matmul(A, $B.L, :$fast) }
multi sub matmul(Cholesky:D $A, Cholesky:D $B, Bool :$fast = False --> TypedMatrix) { matmul($A.L, $B.L, :$fast) }
multi sub matmul(Seq:D $A, MatrixInput \B, Bool :$fast = False --> TypedMatrix) { matmul(reify-seq($A, 'matmul'), B, :$fast) }
multi sub matmul(MatrixInput \A, Seq:D $B, Bool :$fast = False --> TypedMatrix) { matmul(A, reify-seq($B, 'matmul'), :$fast) }
multi sub matmul(Seq:D $A, Seq:D $B, Bool :$fast = False --> TypedMatrix)       { matmul(reify-seq($A, 'matmul'), reify-seq($B, 'matmul'), :$fast) }
multi sub matmul(MatrixInput \A, MatrixInput \B, Bool :$fast = False --> TypedMatrix) {
    my ($fla, $cxa) = scan-mat-flags(A);
    my ($flb, $cxb) = scan-mat-flags(B);
    if !($fast || $*FAST-MATH || $fla || $flb) {
        return exact-matmul(A, B);
    }
    if $cxa || $cxb {
        my ($za, int $m, int $k1, $pa) = extract-cmat(A, 'matmul');
        my ($zb, int $k2, int $n, $pb) = extract-cmat(B, 'matmul');
        X::Math::Linalg::DimensionMismatch.new(
            operation => 'matmul', expected => "($m x $k1) * ($k1 x $n)", got => "($m x $k1) * ($k2 x $n)",
        ).throw if $k1 != $k2;
        my $zc = CArray[num64].allocate(2 * $m * $n);
        $*LINALG-BACKEND.zgemm($m, $n, $k1, $za, $zb, $zc);
        return wrap-cmat($zc, $m, $n, $pa ~~ MatrixBuffer ?? $pa !! $pb);
    }
    my ($ca, int $m, int $k1, $, $pa) = extract-mat(A, 'matmul');
    my ($cb, int $k2, int $n, $, $pb) = extract-mat(B, 'matmul');
    X::Math::Linalg::DimensionMismatch.new(
        operation => 'matmul', expected => "($m x $k1) * ($k1 x $n)", got => "($m x $k1) * ($k2 x $n)",
    ).throw if $k1 != $k2;
    my $cc = CArray[num64].allocate($m * $n);
    $*LINALG-BACKEND.gemm($m, $n, $k1, 1e0, $ca, $cb, 0e0, $cc);
    wrap-mat($cc, $m, $n, $pa ~~ ContiguousMat2D || $pa ~~ MatrixBuffer ?? $pa !! $pb)
}

#| ASCII Texas operator alias for matrix multiplication (A mm B), multiplicative precedence matching *.
proto sub infix:<mm>(|) is equiv(&infix:<*>) is export {*}
multi sub infix:<mm>(--> IdentityMatrix:D)                                   { Identity }
multi sub infix:<mm>(IdentityMatrix:D $ --> IdentityMatrix:D)                { Identity }
multi sub infix:<mm>(Cholesky:D $C --> Cholesky:D)                           { $C }
multi sub infix:<mm>(MatrixInput \A)                                         { A }
multi sub infix:<mm>(IdentityMatrix:D $, IdentityMatrix:D $ --> IdentityMatrix:D) { Identity }
multi sub infix:<mm>(IdentityMatrix:D $, MatrixInput \B --> TypedMatrix)     { matmul(Identity, B) }
multi sub infix:<mm>(MatrixInput \A, IdentityMatrix:D $ --> TypedMatrix)     { matmul(A, Identity) }
multi sub infix:<mm>(Cholesky:D $A, MatrixInput \B --> TypedMatrix)          { matmul($A.L, B) }
multi sub infix:<mm>(MatrixInput \A, Cholesky:D $B --> TypedMatrix)          { matmul(A, $B.L) }
multi sub infix:<mm>(Cholesky:D $A, Cholesky:D $B --> TypedMatrix)           { matmul($A.L, $B.L) }
multi sub infix:<mm>(MatrixInput \A, MatrixInput \B --> TypedMatrix)         { matmul(A, B) }

#| Matrix transpose A^T (or conjugate transpose A^H when :conj) returning TypedMatrix.
proto sub transpose(|) is export {*}
multi sub transpose(IdentityMatrix:D $, Bool :$conj = False, Bool :$fast = False --> IdentityMatrix:D) { Identity }
multi sub transpose(Cholesky:D $C, Bool :$conj = False, Bool :$fast = False --> TypedMatrix) { transpose($C.L, :$conj, :$fast) }
multi sub transpose(Seq:D $A, Bool :$conj = False, Bool :$fast = False --> TypedMatrix) { transpose(reify-seq($A, 'transpose'), :$conj, :$fast) }
multi sub transpose(MatrixInput \A, Bool :$conj = False, Bool :$fast = False --> TypedMatrix) {
    my ($fl, $cx) = scan-mat-flags(A);
    if !($fast || $*FAST-MATH || $fl) {
        return exact-transpose(A, :$conj);
    }
    if $cx {
        my ($za, int $rows, int $cols, $proto) = extract-cmat(A, 'transpose');
        my $zout = CArray[num64].allocate(2 * $rows * $cols);
        $*LINALG-BACKEND.ztranspose($rows, $cols, $za, $zout, $conj);
        return wrap-cmat($zout, $cols, $rows, $proto);
    }
    my ($ca, int $rows, int $cols, $, $proto) = extract-mat(A, 'transpose');
    my $out = CArray[num64].allocate($rows * $cols);
    $*LINALG-BACKEND.transpose($rows, $cols, $ca, $out);
    wrap-mat($out, $cols, $rows, $proto)
}

#| Conjugate transpose (Hermitian adjoint) A^H = transpose(A, :conj).
proto sub adjoint(|) is export {*}
multi sub adjoint(IdentityMatrix:D $, Bool :$fast = False --> IdentityMatrix:D) { Identity }
multi sub adjoint(Cholesky:D $C, Bool :$fast = False --> TypedMatrix)           { $C.U }
multi sub adjoint(Seq:D $A, Bool :$fast = False --> TypedMatrix)                { transpose(reify-seq($A, 'adjoint'), :conj, :$fast) }
multi sub adjoint(MatrixInput \A, Bool :$fast = False --> TypedMatrix)          { transpose(A, :conj, :$fast) }

#| Partial-pivoting LU decomposition P * A = L * U returning a reusable typed LU factorization object.
proto sub lu(|) is export {*}
multi sub lu(Seq:D $A, Bool :$fast = False --> LU:D) { lu(reify-seq($A, 'lu'), :$fast) }
multi sub lu(MatrixInput \A, Bool :$fast = False --> LU:D) {
    my (@ma, int $m, int $n, $, $proto) := extract-exact-mat(A, 'lu');
    require-square($m, $n, 'lu');
    my ($fl, $cx) = scan-mat-flags(A);
    my @in = ($fast || $*FAST-MATH || $fl)
        ?? @ma.map(-> @rw { [@rw.map({ $cx ?? $_.Complex !! $_.Num })] }).Array
        !! @ma;
    my (@L, @U, @perm, int $swaps) := exact-lu-raw(@in, $n);
    LU.new(
        L      => wrap-exact-mat(@L, $n, $n, $proto),
        U      => wrap-exact-mat(@U, $n, $n, $proto),
        pivots => @perm,
        swaps  => $swaps,
    )
}

#| Solve linear system A * x = b (or least-squares via QR/SVD Factorization) with explicit Vector/Matrix dispatch.
proto sub solve(|) is export {*}
multi sub solve(IdentityMatrix:D $, VectorInput \b, Bool :$fast = False --> TypedVector) { matvec(Identity, b, :$fast) }
multi sub solve(IdentityMatrix:D $, MatrixInput \B, Bool :$fast = False --> TypedMatrix) { normalize-mat-copy(B, 'solve', $fast) }
multi sub solve(Factorization:D $F, VectorInput \b, Bool :$fast = False --> TypedVector) { $F.solve(b) }
multi sub solve(Factorization:D $F, MatrixInput \B, Bool :$fast = False --> TypedMatrix) { $F.solve(B) }
multi sub solve(Seq:D $A, VectorInput \b, Bool :$fast = False --> TypedVector) { solve(reify-seq($A, 'solve'), b, :$fast) }
multi sub solve(Seq:D $A, MatrixInput \B, Bool :$fast = False --> TypedMatrix) { solve(reify-seq($A, 'solve'), B, :$fast) }
multi sub solve(Seq:D $A, Seq:D $b, Bool :$fast = False) { solve(reify-seq($A, 'solve'), reify-seq($b, 'solve'), :$fast) }
multi sub solve(MatrixInput \A, Seq:D $b, Bool :$fast = False) {
    my $rb = reify-seq($b, 'solve');
    $rb ~~ VectorInput ?? solve(A, $rb, :$fast) !! solve(A, $rb, :$fast)
}
multi sub solve(MatrixInput \A, VectorInput \b, Bool :$fast = False --> TypedVector) {
    my ($fla, $cxa) = scan-mat-flags(A);
    my ($flb, $cxb) = scan-vec-flags(b);
    if !($fast || $*FAST-MATH || $fla || $flb) {
        return exact-solve-vec(A, b);
    }
    if $cxa || $cxb {
        my ($za, int $m, int $n) = extract-cmat(A, 'solve');
        require-square($m, $n, 'solve');
        my ($zb, int $bn, $pb) = extract-cvec(b, 'solve');
        X::Math::Linalg::DimensionMismatch.new(operation => 'solve', expected => "length $n", got => "length $bn").throw if $bn != $n;
        my $zx = CArray[num64].allocate(2 * $n);
        my int $info = $*LINALG-BACKEND.zsolve($n, 1, $za, $zb, $zx);
        X::Math::Linalg::Singular.new(operation => 'solve', :$info).throw if $info != 0;
        return wrap-cvec($zx, $n, $pb);
    }
    my ($ca, int $m, int $n, Bool $own-a) = extract-mat(A, 'solve');
    require-square($m, $n, 'solve');
    my ($cb, int $bn, Bool $own-b, $pb) = extract-vec(b, 'solve');
    X::Math::Linalg::DimensionMismatch.new(operation => 'solve', expected => "length $n", got => "length $bn").throw if $bn != $n;
    if $own-a && $own-b {
        my int $info = $*LINALG-BACKEND.solve-inplace($n, 1, $ca, $cb);
        X::Math::Linalg::Singular.new(operation => 'solve', :$info).throw if $info != 0;
        return wrap-vec($cb, $n, $pb);
    }
    my $out = CArray[num64].allocate($n);
    my int $info = $*LINALG-BACKEND.solve($n, 1, $ca, $cb, $out);
    X::Math::Linalg::Singular.new(operation => 'solve', :$info).throw if $info != 0;
    wrap-vec($out, $n, $pb)
}
multi sub solve(MatrixInput \A, MatrixInput \B, Bool :$fast = False --> TypedMatrix) {
    my ($fla, $cxa) = scan-mat-flags(A);
    my ($flb, $cxb) = scan-mat-flags(B);
    if !($fast || $*FAST-MATH || $fla || $flb) {
        return exact-solve-mat(A, B);
    }
    if $cxa || $cxb {
        my ($za, int $m, int $n, $pa) = extract-cmat(A, 'solve');
        require-square($m, $n, 'solve');
        my ($zb, int $bm, int $nrhs, $pb) = extract-cmat(B, 'solve');
        X::Math::Linalg::DimensionMismatch.new(operation => 'solve', expected => "$n rows", got => "$bm rows").throw if $bm != $n;
        my $zx = CArray[num64].allocate(2 * $n * $nrhs);
        my int $info = $*LINALG-BACKEND.zsolve($n, $nrhs, $za, $zb, $zx);
        X::Math::Linalg::Singular.new(operation => 'solve', :$info).throw if $info != 0;
        return wrap-cmat($zx, $n, $nrhs, $pb ~~ MatrixBuffer ?? $pb !! $pa);
    }
    my ($ca, int $m, int $n, Bool $own-a, $pa) = extract-mat(A, 'solve');
    require-square($m, $n, 'solve');
    my ($cb, int $bm, int $nrhs, Bool $own-b, $pb) = extract-mat(B, 'solve');
    X::Math::Linalg::DimensionMismatch.new(operation => 'solve', expected => "$n rows", got => "$bm rows").throw if $bm != $n;
    my $proto = ($pb ~~ ContiguousMat2D || $pb ~~ MatrixBuffer) ?? $pb !! $pa;
    if $own-a && $own-b {
        my int $info = $*LINALG-BACKEND.solve-inplace($n, $nrhs, $ca, $cb);
        X::Math::Linalg::Singular.new(operation => 'solve', :$info).throw if $info != 0;
        return wrap-mat($cb, $n, $nrhs, $proto);
    }
    my $out = CArray[num64].allocate($n * $nrhs);
    my int $info = $*LINALG-BACKEND.solve($n, $nrhs, $ca, $cb, $out);
    X::Math::Linalg::Singular.new(operation => 'solve', :$info).throw if $info != 0;
    wrap-mat($out, $n, $nrhs, $proto)
}

#| Matrix inverse A^-1 returning TypedMatrix (or Identity for Identity).
proto sub inv(|) is export {*}
multi sub inv(IdentityMatrix:D $, Bool :$fast = False --> IdentityMatrix:D) { Identity }
multi sub inv(LU:D $F --> TypedMatrix)       { $F.inv }
multi sub inv(Cholesky:D $F --> TypedMatrix) { $F.inv }
multi sub inv(Seq:D $A, Bool :$fast = False --> TypedMatrix) { inv(reify-seq($A, 'inv'), :$fast) }
multi sub inv(MatrixInput \A, Bool :$fast = False --> TypedMatrix) {
    my ($fl, $cx) = scan-mat-flags(A);
    if !($fast || $*FAST-MATH || $fl) {
        return exact-inv(A);
    }
    if $cx {
        my ($za, int $m, int $n, $proto) = extract-cmat(A, 'inv');
        require-square($m, $n, 'inv');
        my $zout = CArray[num64].allocate(2 * $n * $n);
        my int $info = $*LINALG-BACKEND.zinv($n, $za, $zout);
        X::Math::Linalg::Singular.new(operation => 'inv', :$info).throw if $info != 0;
        return wrap-cmat($zout, $n, $n, $proto);
    }
    my ($ca, int $m, int $n, Bool $owned, $proto) = extract-mat(A, 'inv');
    require-square($m, $n, 'inv');
    if $owned {
        my int $info = $*LINALG-BACKEND.inv-inplace($n, $ca);
        X::Math::Linalg::Singular.new(operation => 'inv', :$info).throw if $info != 0;
        return wrap-mat($ca, $n, $n, $proto);
    }
    my $out = CArray[num64].allocate($n * $n);
    my int $info = $*LINALG-BACKEND.inv($n, $ca, $out);
    X::Math::Linalg::Singular.new(operation => 'inv', :$info).throw if $info != 0;
    wrap-mat($out, $n, $n, $proto)
}

#| Matrix determinant det(A) returning exact Int / Rat / FatRat / Complex / Num.
proto sub det(|) is export {*}
multi sub det(IdentityMatrix:D $, Bool :$fast = False --> Numeric:D) { ($fast || $*FAST-MATH) ?? 1e0 !! 1 }
multi sub det(LU:D $F --> Numeric:D)     { $F.det }
multi sub det(Cholesky:D $F --> Real:D)  { $F.det }
multi sub det(Eigen:D $F --> Num:D)      { $F.det }
multi sub det(Seq:D $A, Bool :$fast = False --> Numeric:D) { det(reify-seq($A, 'det'), :$fast) }
multi sub det(MatrixInput \A, Bool :$fast = False --> Numeric:D) {
    my ($fl, $cx) = scan-mat-flags(A);
    if !($fast || $*FAST-MATH || $fl) {
        return exact-det(A);
    }
    if $cx {
        my ($za, int $m, int $n) = extract-cmat(A, 'det');
        require-square($m, $n, 'det');
        return $*LINALG-BACKEND.zdet($n, $za);
    }
    my ($ca, int $m, int $n, Bool $owned) = extract-mat(A, 'det');
    require-square($m, $n, 'det');
    ($owned ?? $*LINALG-BACKEND.det-inplace($n, $ca) !! $*LINALG-BACKEND.det($n, $ca)).Num
}

#| Cholesky factorization A = L * L^H for real SPD or complex HPD matrices returning typed Cholesky.
proto sub cholesky(|) is export {*}
multi sub cholesky(IdentityMatrix:D $, Bool :$fast = False --> IdentityMatrix:D) { Identity }
multi sub cholesky(Seq:D $A, Bool :$fast = False --> Cholesky:D) { cholesky(reify-seq($A, 'cholesky'), :$fast) }
multi sub cholesky(MatrixInput \A, Bool :$fast = False --> Cholesky:D) {
    my ($, $cx) = scan-mat-flags(A);
    if $cx {
        my ($za, int $m, int $n, $proto) = extract-cmat(A, 'cholesky');
        require-square($m, $n, 'cholesky');
        my $zL = CArray[num64].allocate(2 * $n * $n);
        my int $info = $*LINALG-BACKEND.zcholesky($n, $za, $zL);
        X::Math::Linalg::NotPositiveDefinite.new(leading-minor => $info).throw if $info != 0;
        return Cholesky.new(L => wrap-cmat($zL, $n, $n, $proto));
    }
    my ($ca, int $m, int $n, Bool $owned, $proto) = extract-mat(A, 'cholesky');
    require-square($m, $n, 'cholesky');
    if $owned {
        my int $info = $*LINALG-BACKEND.cholesky-inplace($n, $ca);
        X::Math::Linalg::NotPositiveDefinite.new(leading-minor => $info).throw if $info != 0;
        return Cholesky.new(L => wrap-mat($ca, $n, $n, $proto));
    }
    my $L = CArray[num64].allocate($n * $n);
    my int $info = $*LINALG-BACKEND.cholesky($n, $ca, $L);
    X::Math::Linalg::NotPositiveDefinite.new(leading-minor => $info).throw if $info != 0;
    Cholesky.new(L => wrap-mat($L, $n, $n, $proto))
}

#| Reduced QR decomposition A = Q * R returning typed QR factorization (supports ($Q, $R) destructuring and .solve).
proto sub qr(|) is export {*}
multi sub qr(IdentityMatrix:D $, Bool :$fast = False --> List:D) { (Identity, Identity) }
multi sub qr(Seq:D $A, Bool :$fast = False --> QR:D) { qr(reify-seq($A, 'qr'), :$fast) }
multi sub qr(MatrixInput \A, Bool :$fast = False --> QR:D) {
    my ($, $cx) = scan-mat-flags(A);
    if $cx {
        my ($za, int $m, int $n, $proto) = extract-cmat(A, 'qr');
        my int $k = $m < $n ?? $m !! $n;
        my $zQ = CArray[num64].allocate(2 * $m * $k);
        my $zR = CArray[num64].allocate(2 * $k * $n);
        my int $info = $*LINALG-BACKEND.zqr($m, $n, $za, $zQ, $zR);
        X::Math::Linalg::InvalidArgument.new(operation => 'qr', reason => "LAPACK zqr failed (info=$info)").throw if $info != 0;
        return QR.new(Q => wrap-cmat($zQ, $m, $k, $proto), R => wrap-cmat($zR, $k, $n, $proto));
    }
    my ($ca, int $m, int $n, $, $proto) = extract-mat(A, 'qr');
    my int $k = $m < $n ?? $m !! $n;
    my $Q = CArray[num64].allocate($m * $k);
    my $R = CArray[num64].allocate($k * $n);
    my int $info = $*LINALG-BACKEND.qr($m, $n, $ca, $Q, $R);
    X::Math::Linalg::InvalidArgument.new(operation => 'qr', reason => "LAPACK qr failed (info=$info)").throw if $info != 0;
    QR.new(Q => wrap-mat($Q, $m, $k, $proto), R => wrap-mat($R, $k, $n, $proto))
}

#| Thin Singular Value Decomposition A = U * diag(S) * Vt returning typed SVD factorization.
proto sub svd(|) is export {*}
multi sub svd(Seq:D $A, Bool :$fast = False --> SVD:D) { svd(reify-seq($A, 'svd'), :$fast) }
multi sub svd(MatrixInput \A, Bool :$fast = False --> SVD:D) {
    my ($, $cx) = scan-mat-flags(A);
    if $cx {
        my ($za, int $m, int $n, $proto) = extract-cmat(A, 'svd');
        my int $k = $m < $n ?? $m !! $n;
        my $zU  = CArray[num64].allocate(2 * $m * $k);
        my $S   = CArray[num64].allocate($k);
        my $zVt = CArray[num64].allocate(2 * $k * $n);
        my int $info = $*LINALG-BACKEND.zsvd($m, $n, $za, $zU, $S, $zVt);
        X::Math::Linalg::InvalidArgument.new(operation => 'svd', reason => "SVD failed to converge (info=$info)").throw if $info != 0;
        return SVD.new(U => wrap-cmat($zU, $m, $k, $proto), S => wrap-vec($S, $k), Vt => wrap-cmat($zVt, $k, $n, $proto));
    }
    my ($ca, int $m, int $n, $, $proto) = extract-mat(A, 'svd');
    my int $k = $m < $n ?? $m !! $n;
    my $U  = CArray[num64].allocate($m * $k);
    my $S  = CArray[num64].allocate($k);
    my $Vt = CArray[num64].allocate($k * $n);
    my int $info = $*LINALG-BACKEND.svd($m, $n, $ca, $U, $S, $Vt);
    X::Math::Linalg::InvalidArgument.new(operation => 'svd', reason => "SVD failed to converge (info=$info)").throw if $info != 0;
    SVD.new(U => wrap-mat($U, $m, $k, $proto), S => wrap-vec($S, $k), Vt => wrap-mat($Vt, $k, $n, $proto))
}

#| Symmetric / Hermitian eigendecomposition A = V * diag(values) * V^H returning typed Eigen factorization.
proto sub eigh(|) is export {*}
multi sub eigh(Seq:D $A, Bool :$check-symmetric = True, Real :$tolerance = $*TOLERANCE, Bool :$fast = False --> Eigen:D) {
    eigh(reify-seq($A, 'eigh'), :$check-symmetric, :$tolerance, :$fast)
}
multi sub eigh(MatrixInput \A, Bool :$check-symmetric = True, Real :$tolerance = $*TOLERANCE, Bool :$fast = False --> Eigen:D) {
    my Bool $skip-check = !$check-symmetric || (A ~~ MatrixBuffer && A.is-hermitian);
    my ($, $cx) = scan-mat-flags(A);
    my num64 $tol = $tolerance.Num;

    if $cx {
        my ($za, int $m, int $n, $proto) = extract-cmat(A, 'eigh');
        require-square($m, $n, 'eigh');
        if !$skip-check {
            my num64 $max-diff = 0e0;
            loop (my int $j = 0; $j < $n; $j = $j + 1) {
                my num64 $d-im = abs($za[2 * ($j * $n + $j) + 1]);
                $max-diff = $d-im if $d-im > $max-diff;
                loop (my int $i = $j + 1; $i < $n; $i = $i + 1) {
                    my int $ij = 2 * ($j * $n + $i);
                    my int $ji = 2 * ($i * $n + $j);
                    my num64 $dr = $za[$ij] - $za[$ji];
                    my num64 $di = $za[$ij + 1] + $za[$ji + 1];
                    my num64 $diff = sqrt($dr * $dr + $di * $di);
                    $max-diff = $diff if $diff > $max-diff;
                }
            }
            X::Math::Linalg::NotSymmetric.new(max-diff => $max-diff).throw if $max-diff > $tol;
        }
        my $W  = CArray[num64].allocate($n);
        my $zV = CArray[num64].allocate(2 * $n * $n);
        my int $info = $*LINALG-BACKEND.zeigh($n, $za, $W, $zV);
        X::Math::Linalg::InvalidArgument.new(operation => 'eigh', reason => "zeigh failed to converge (info=$info)").throw if $info != 0;
        return Eigen.new(values => wrap-vec($W, $n), vectors => wrap-cmat($zV, $n, $n, $proto));
    }

    my ($ca, int $m, int $n, $, $proto) = extract-mat(A, 'eigh');
    require-square($m, $n, 'eigh');
    if !$skip-check {
        my num64 $max-diff = 0e0;
        loop (my int $j = 0; $j < $n; $j = $j + 1) {
            loop (my int $i = $j + 1; $i < $n; $i = $i + 1) {
                my num64 $diff = abs($ca[$j * $n + $i] - $ca[$i * $n + $j]);
                $max-diff = $diff if $diff > $max-diff;
            }
        }
        X::Math::Linalg::NotSymmetric.new(max-diff => $max-diff).throw if $max-diff > $tol;
    }
    my $W = CArray[num64].allocate($n);
    my $V = CArray[num64].allocate($n * $n);
    my int $info = $*LINALG-BACKEND.eigh($n, $ca, $W, $V);
    X::Math::Linalg::InvalidArgument.new(operation => 'eigh', reason => "eigh failed to converge (info=$info)").throw if $info != 0;
    Eigen.new(values => wrap-vec($W, $n), vectors => wrap-mat($V, $n, $n, $proto))
}

=begin pod

=head1 NAME

Math::Linalg - Explicitly-typed, exact-first Raku Linear Algebra with Complex & BLAS/LAPACK (SIMD) kernels

=head1 SYNOPSIS

=begin code :lang<raku>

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

=end code

=head1 DESCRIPTION

C<Math::Linalg> provides explicitly-typed, exact-first Linear Algebra for Raku using Raku's multi-dispatch, C<subset> constraints (C<PositiveInt>, C<VectorInput>, C<MatrixInput>, C<TypedVector>, C<TypedMatrix>), parametric buffer roles (C<VectorBuffer[::T]>, C<MatrixBuffer[::T]>, C<ContiguousBuffer>), and typed factorization objects (C<LU>, C<Cholesky>, C<QR>, C<SVD>, C<Eigen>), backed by OpenBLAS / reference BLAS + LAPACK (real C<d*> and complex C<z*>) and a zero-dependency C<PureRakuBackend>.

=head1 AUTHOR

Rafael Alisson Schipiura <rafaelschipiura@gmail.com>

=head1 COPYRIGHT AND LICENSE

Copyright 2026 Rafael Alisson Schipiura

This library is free software; you can redistribute it and/or modify it under the Artistic License 2.0.

=end pod
