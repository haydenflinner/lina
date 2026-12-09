#[cfg(feature = "tensor")]
test_run!(
    tensor_nabla_1d_and_2d,
    r#"{
        use std::tensor::tensor;
        // 1D linear ramp [0, 2, 4, 6] has exact gradient [2, 2, 2, 2] via native `∇` prefix!
        let r = tensor([0.0, 2.0, 4.0, 6.0])!;
        let dr = (∇ r).to_list();

        // 2D plane f(y, x) = 3*y + 5*x has ∂f/∂y = 3, ∂f/∂x = 5 everywhere
        let plane = tensor([
            [0.0, 5.0, 10.0],
            [3.0, 8.0, 13.0],
            [6.0, 11.0, 16.0],
        ])!;
        let g = ∇ plane;
        let sh = g.shape();
        let dy = plane.diff(0)!;
        let dx = plane.diff(1)!;
        let gm = plane.grad_mag();
        let div_g = g.div()!;

        // Quadratic bowl f(y,x) = y^2 + x^2 has interior Laplacian ∇²f = 4
        let bowl = tensor([
            [0.0, 1.0, 4.0],
            [1.0, 2.0, 5.0],
            [4.0, 5.0, 8.0],
        ])!;
        let lap = bowl.laplacian().to_list();

        (dr[0] - 2.0).abs() < 0.001
            && (dr[2] - 2.0).abs() < 0.001
            && sh == [2, 3, 3]
            && (dy.mean()!.item()! - 3.0).abs() < 0.001
            && (dx.mean()!.item()! - 5.0).abs() < 0.001
            && (gm.mean()!.item()! - (34.0).sqrt()).abs() < 0.01
            && (div_g.mean()!.item()!).abs() < 0.01
            && (lap[1][1] - 4.0).abs() < 0.01
    }"# => "true"
);

#[cfg(feature = "tensor")]
test_run!(
    tensor_fft_spectrum_and_ifft_roundtrip,
    r#"{
        use std::tensor::tensor;
        use std::math::PI;
        // Pure cosine wave of frequency k=2 over N=8 samples: cos(2*pi*2*n/8)
        let sig = tensor([
            (2.0 * PI * 2.0 * 0.0 / 8.0).cos(),
            (2.0 * PI * 2.0 * 1.0 / 8.0).cos(),
            (2.0 * PI * 2.0 * 2.0 / 8.0).cos(),
            (2.0 * PI * 2.0 * 3.0 / 8.0).cos(),
            (2.0 * PI * 2.0 * 4.0 / 8.0).cos(),
            (2.0 * PI * 2.0 * 5.0 / 8.0).cos(),
            (2.0 * PI * 2.0 * 6.0 / 8.0).cos(),
            (2.0 * PI * 2.0 * 7.0 / 8.0).cos(),
        ])!;
        let (re, im) = sig.fft();
        let spec = sig.spectrum().to_list();
        let (back_re, back_im) = re.ifft(im)!;
        let err = (back_re - sig).abs()!.max()!.item()!;
        let im_err = back_im.abs()!.max()!.item()!;

        // Cosine at bin 2 has magnitude N/2 = 4.0 at bins 2 and 6, ~0 elsewhere
        (spec[2] - 4.0).abs() < 0.001
            && (spec[6] - 4.0).abs() < 0.001
            && spec[0].abs() < 0.001
            && spec[1].abs() < 0.001
            && err < 0.001
            && im_err < 0.001
    }"# => "true"
);

test_run!(
    autodiff_dual_scalar_and_multivariable_grad,
    r#"{
        // d/dx (x^3 + sin(x)) at x=2 is 3*4 + cos(2)
        let df = autodiff(|x| x * x * x + x.sin(), 2.0);
        let want = 12.0 + (2.0).cos();

        // ∇(x^2 * y + exp(y)) at (3, 1) is [2*x*y, x^2 + exp(y)] = [6, 9 + e]
        let g = autodiff_grad(|v| v[0] * v[0] * v[1] + v[1].exp(), [3.0, 1.0]);
        (df - want).abs() < 0.000001
            && (g[0] - 6.0).abs() < 0.000001
            && (g[1] - (9.0 + (1.0).exp())).abs() < 0.000001
    }"# => "true"
);

#[cfg(feature = "tensor")]
test_run!(
    tensor_transpose_glyph_kron_iota_product_scan_reduce,
    r#"{
        use std::tensor::tensor;
        // Postfix Aᵀ and .trans()
        let a = tensor([[1.0, 2.0], [3.0, 4.0]])!;
        let at = aᵀ!;
        let at2 = a.trans()!;
        let at_list = at.to_list();

        // Kronecker product A ⊠ B (2x2 ⊠ 2x3 -> 4x6) and higher-rank 3D Kronecker
        let b = tensor([[1.0, 0.0, -1.0], [2.0, 1.0, 0.0]])!;
        let k = (a ⊠ b)!;
        let kl = k.to_list();

        // 3D higher-rank iota & Kronecker
        let g3 = std::tensor::iota([2, 2, 3], 2)!;
        let k3 = (tensor([[[2.0]]])! ⊠ g3)!;

        // Product reduction `∏ t`, `prod_dim`, `scan_add`
        let p_all = (∏ a).item()!;
        let p_row = a.prod_dim(1)!.to_list();
        let sc = a.scan_add(1)!.to_list();

        // `ι(n)`, `scan`, `reduce`
        let idx = ι(5);
        let running = scan([1, 2, 3, 4], 0, |acc, x| acc + x);
        let total = reduce([2, 3, 4], |x, y| x * y);

        at_list[0][1] == 3.0
            && at_list[1][0] == 2.0
            && at2.to_list()[0][1] == 3.0
            && k.shape() == [4, 6]
            && kl[0][2] == -1.0
            && kl[3][3] == 8.0
            && g3.shape() == [2, 2, 3]
            && k3.to_list()[1][1][2] == 4.0
            && (p_all - 24.0).abs() < 0.001
            && (p_row[1][0] - 12.0).abs() < 0.001
            && (sc[1][1] - 7.0).abs() < 0.001
            && idx == [0, 1, 2, 3, 4]
            && running == [1, 3, 6, 10]
            && total == 24
    }"# => "true"
);
