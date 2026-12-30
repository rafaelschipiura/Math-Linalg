use v6.d;

unit module Test::Linalg;

use Test;
use Math::Linalg::Kernel;

#| All three backends (OpenBLAS, Reference BLAS, Pure Raku) for xt/ multi-backend testing.
sub all-backends() is export {
    (
        Math::Linalg::Kernel::OpenBlasLapackBackend.new,
        Math::Linalg::Kernel::RefBlasLapackBackend.new,
        Math::Linalg::Kernel::PureRakuBackend.new,
    )
}

sub approx-mat(@A, @B, Num $tol = 1e-9, Str $msg = 'matrix approx') is export {
    is-deeply @A.shape, @B.shape, "$msg (shape)";
    my ($r, $c) = @A.shape;
    my Bool $ok = True;
    for ^$r -> $i {
        for ^$c -> $j {
            if abs(@A[$i;$j] - @B[$i;$j]) > $tol {
                $ok = False;
                diag "Mismatch at ($i,$j): got {@A[$i;$j]}, expected {@B[$i;$j]}";
            }
        }
    }
    ok $ok, $msg;
}

sub approx-vec(@a, @b, Num $tol = 1e-9, Str $msg = 'vector approx') is export {
    is @a.elems, @b.elems, "$msg (elems)";
    my Bool $ok = True;
    for ^@a.elems -> $i {
        if abs(@a[$i] - @b[$i]) > $tol {
            $ok = False;
            diag "Mismatch at [$i]: got {@a[$i]}, expected {@b[$i]}";
        }
    }
    ok $ok, $msg;
}
