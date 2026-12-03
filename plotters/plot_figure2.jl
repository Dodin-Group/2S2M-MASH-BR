import CairoMakie
using NPZ
using LaTeXStrings
using Statistics
using Printf

const GeometryBasics = CairoMakie.GeometryBasics

const TARGET_MANUSCRIPT_PPI = parse(Float64, get(ENV, "MASH_BR_RASTER_PPI", "600"))
# Account for the structural figure's 15.5971% print reduction and CairoMakie's 96 ppi raster base.
const FIGURE2_MANUSCRIPT_SCALE = 192.0 / 1231.0
const FIGURE2_RASTER_SCALE = TARGET_MANUSCRIPT_PPI * FIGURE2_MANUSCRIPT_SCALE / 96.0

CairoMakie.activate!()
if isdefined(CairoMakie, :theme_latexfonts)
    CairoMakie.set_theme!(CairoMakie.theme_latexfonts())
end

to_fvec(a) = Float64.(vec(a))
to_ivec(a) = Int.(vec(a))

"""Draw the three selected eigenstates and PES from `prepare_eigenstructure_plot_data` output."""
function plot_panel_from_npz(npzpath; outpath, figsize = (4000, 2100), base_font = 105)
    d = NPZ.npzread(npzpath)

    x = to_fvec(d["x"])
    phi = to_fvec(d["phi_sorted"])

    coordinate_phi_ticks = [-50, 50, 150, 250]
    visible_levels = to_ivec(d["visible_levels"])
    eps_cm_visible = to_fvec(d["eps_cm_visible"])
    marginal_frac = Array(d["marginal_frac"])

    V00_cm = to_fvec(d["V00_cm"])
    V11_cm = to_fvec(d["V11_cm"])
    Vm_cm = to_fvec(d["Vm_cm"])
    Vp_cm = to_fvec(d["Vp_cm"])

    row_states = to_ivec(d["row_states"])
    y_min = Float64(to_fvec(d["y_min"])[1])
    n_phi_segments = Int(to_ivec(d["n_phi_segments"])[1])
    n_color_bins = Int(to_ivec(d["n_color_bins"])[1])

    y_max = Float64(to_fvec(d["y_max"])[1])
    plot_level_mask = eps_cm_visible .<= y_max
    visible_levels_for_plot = visible_levels[plot_level_mask]

    row_roles = ["U", "C", "L"]
    row_role_labels = ["|U⟩", "|C⟩", "|L⟩"]

    idx_map = Dict(visible_levels[k] => k for k in eachindex(visible_levels))
    rep_set = Set(row_states)

    P0_rows = Array(d["P0_rows"])
    P1_rows = Array(d["P1_rows"])

    zcap0 = max(quantile(vec(P0_rows), 0.997), maximum(P0_rows) * 1e-6, Base.eps(Float64))
    zcap1 = max(quantile(vec(P1_rows), 0.997), maximum(P1_rows) * 1e-6, Base.eps(Float64))
    Q0 = clamp.(P0_rows ./ zcap0, 0.0, 1.0)
    Q1 = clamp.(P1_rows ./ zcap1, 0.0, 1.0)
    # Pool U/C/L densities within each sheet for a 99.7th-percentile cap. One percent of the cap maps
    # to 14 percent intensity, with no spatial smoothing.
    gamma = log(0.14) / log(0.01)
    Q0 .= Q0 .^ gamma
    Q1 .= Q1 .^ gamma

    bg_levels = [n for n in visible_levels_for_plot if !(n in rep_set)]

    diff_diab = V00_cm .- V11_cm
    phi_ci = Float64[]
    for j = 1:(length(diff_diab)-1)
        if diff_diab[j] * diff_diab[j+1] < 0
            t = diff_diab[j] / (diff_diab[j] - diff_diab[j+1])
            push!(phi_ci, phi[j] + t * (phi[j+1] - phi[j]))
        end
    end

    E_ci = Float64[]
    for phic in phi_ci
        idx_near = argmin(abs.(phi .- phic))
        push!(E_ci, 0.5 * (Vm_cm[idx_near] + Vp_cm[idx_near]))
    end

    deep_red = CairoMakie.RGBf(0.78, 0.05, 0.05)
    cool_purple = CairoMakie.RGBf(0.15, 0.25, 0.90)
    neutral_white = CairoMakie.RGBf(253 / 255, 251 / 255, 243 / 255)
    cmap_S0 = CairoMakie.cgrad([neutral_white, deep_red])
    cmap_S1 = CairoMakie.cgrad([neutral_white, cool_purple])

    fig = CairoMakie.Figure(size = figsize, fontsize = base_font)

    left_gl = fig[1, 1] = CairoMakie.GridLayout()

    y_tick_vals = Float64[]
    v = 0.0
    while v <= y_max
        push!(y_tick_vals, v)
        v += 0.5e4
    end
    y_tick_labs = [@sprintf("%.1f", v / 1e4) for v in y_tick_vals]
    y_tick_labs[1] = "0"

    ax_pes = CairoMakie.Axis(
        fig[1, 2],
        xlabel = L"\phi\ (\mathrm{deg})",
        ylabel = L"E_n - E_0\ (\mathrm{cm}^{-1})",
        title = L"\mathrm{PES\ at\ }x=0",
        yticks = (y_tick_vals, y_tick_labs),
    )

    phi_span = maximum(phi) - minimum(phi)
    x_span = maximum(x) - minimum(x)
    shared_tick_font = base_font - 27
    coordinate_y_tick_font = shared_tick_font - 8
    annotation_font = base_font - 20
    axis_label_font = base_font - 17
    title_font = base_font - 9
    colourbar_tick_font = shared_tick_font
    colourbar_label_font = axis_label_font
    coordinate_label_font = axis_label_font
    shared_tick_size = 14
    shared_tick_width = 3.25
    shared_tick_pad = 24

    hm0 = Any[]
    hm1 = Any[]
    all_hm_axes = CairoMakie.Axis[]

    # Interpolate linearly between sampled field values; rasterise only that field. The axes and
    # annotations remain vector graphics.
    n_x = length(x)
    n_phi = length(phi)
    grid_index(ix, iphi) = (ix - 1) * n_phi + iphi
    density_vertices = [CairoMakie.Point2f(phi[iphi], x[ix]) for ix = 1:n_x for iphi = 1:n_phi]
    density_faces = GeometryBasics.GLTriangleFace[]
    for ix = 1:(n_x-1), iphi = 1:(n_phi-1)
        a = grid_index(ix, iphi)
        b = grid_index(ix, iphi + 1)
        c = grid_index(ix + 1, iphi + 1)
        d = grid_index(ix + 1, iphi)
        push!(
            density_faces,
            GeometryBasics.GLTriangleFace(a, b, c),
            GeometryBasics.GLTriangleFace(a, c, d),
        )
    end
    density_mesh = GeometryBasics.Mesh(density_vertices, density_faces)

    for i = 1:3
        upper_row = 2i - 1
        lower_row = 2i
        role_label = CairoMakie.Label(
            left_gl[upper_row:lower_row, 1],
            row_role_labels[i];
            fontsize = annotation_font,
            halign = :center,
            valign = :top,
        )
        CairoMakie.translate!(role_label.blockscene, 34, 0, 0)
        x_label = CairoMakie.Label(
            left_gl[upper_row:lower_row, 2],
            L"x";
            fontsize = coordinate_label_font,
            rotation = pi / 2,
            halign = :center,
            valign = :center,
        )
        CairoMakie.translate!(x_label.blockscene, 66, -14, 0)

        ax1 = CairoMakie.Axis(left_gl[upper_row, 3])
        ax0 = CairoMakie.Axis(left_gl[lower_row, 3])
        push!(all_hm_axes, ax1, ax0)

        p0i = @view Q0[i, :, :]
        p1i = @view Q1[i, :, :]

        colours1 = Float32[p1i[ix, iphi] for ix = 1:n_x for iphi = 1:n_phi]
        colours0 = Float32[p0i[ix, iphi] for ix = 1:n_x for iphi = 1:n_phi]
        h1 = CairoMakie.mesh!(
            ax1,
            density_mesh;
            color = colours1,
            colormap = cmap_S1,
            colorrange = (0.0, 1.0),
            interpolate = true,
            lowclip = neutral_white,
            highclip = cool_purple,
            rasterize = FIGURE2_RASTER_SCALE,
        )
        h0 = CairoMakie.mesh!(
            ax0,
            density_mesh;
            color = colours0,
            colormap = cmap_S0,
            colorrange = (0.0, 1.0),
            interpolate = true,
            lowclip = neutral_white,
            highclip = deep_red,
            rasterize = FIGURE2_RASTER_SCALE,
        )
        push!(hm0, h0)
        push!(hm1, h1)

        ax0.xticks = coordinate_phi_ticks
        ax1.xticks = coordinate_phi_ticks
        ax1.yticks = [0, 6]
        ax0.yticks = [-6, 0]
        CairoMakie.xlims!(ax0, minimum(phi), maximum(phi))
        CairoMakie.xlims!(ax1, minimum(phi), maximum(phi))
        CairoMakie.ylims!(ax0, minimum(x), maximum(x))
        CairoMakie.ylims!(ax1, minimum(x), maximum(x))

        ax0.xticklabelsize = coordinate_y_tick_font
        ax1.xticklabelsize = coordinate_y_tick_font
        ax0.yticklabelsize = coordinate_y_tick_font
        ax1.yticklabelsize = coordinate_y_tick_font

        for ax in (ax1, ax0)
            ax.xtickalign = 0.0
            ax.ytickalign = 0.0
            ax.xticksize = shared_tick_size
            ax.yticksize = shared_tick_size
            ax.xtickwidth = shared_tick_width
            ax.ytickwidth = shared_tick_width
            ax.xticksmirrored = false
            ax.yticksmirrored = false
            ax.spinewidth = shared_tick_width
            ax.xticklabelpad = shared_tick_pad
            ax.yticklabelpad = shared_tick_pad
        end
        ax1.xaxisposition = :bottom
        ax0.xaxisposition = :bottom

        CairoMakie.hidexdecorations!(ax1)
        if i < 3
            CairoMakie.hidexdecorations!(ax0)
        else
            ax0.xlabel = L"\phi\ (\mathrm{deg})"
            ax0.xlabelsize = coordinate_label_font
        end

        if i == 3
            phi_lab = minimum(phi) + 0.06 * phi_span
            x_lab = minimum(x) + 0.88 * x_span
            CairoMakie.text!(
                ax1,
                phi_lab,
                x_lab;
                text = L"S_1",
                color = :black,
                fontsize = annotation_font,
                align = (:left, :top),
            )
            CairoMakie.text!(
                ax0,
                phi_lab,
                x_lab;
                text = L"S_0",
                color = :black,
                fontsize = annotation_font,
                align = (:left, :top),
            )
        end
    end

    for ax in all_hm_axes
        CairoMakie.vlines!(ax, phi_ci; color = (:black, 0.85), linewidth = 4.0, linestyle = :dash)
    end

    cb1 = CairoMakie.Colorbar(left_gl[1:6, 4], hm1[1], width = 26, ticks = (Float64[], String[]))
    cb0 = CairoMakie.Colorbar(
        left_gl[1:6, 5],
        hm0[1],
        width = 26,
        ticks = ([0.0, 1.0], ["0", "sat."]),
    )
    cb0.ticklabelsize = colourbar_tick_font
    cb1.ticklabelsize = colourbar_tick_font
    for cb in (cb1, cb0)
        cb.spinewidth = shared_tick_width
        cb.tickwidth = shared_tick_width
        cb.ticksize = shared_tick_size
        cb.topspinecolor = :black
        cb.bottomspinecolor = :black
        cb.leftspinecolor = :black
        cb.rightspinecolor = :black
    end

    CairoMakie.colsize!(left_gl, 1, CairoMakie.Fixed(140))
    CairoMakie.colsize!(left_gl, 2, CairoMakie.Fixed(50))
    CairoMakie.colsize!(left_gl, 4, CairoMakie.Fixed(26))
    CairoMakie.colsize!(left_gl, 5, CairoMakie.Fixed(26))
    for row = 1:6
        CairoMakie.rowsize!(left_gl, row, CairoMakie.Relative(1 / 6))
    end
    CairoMakie.colgap!(left_gl, 1, 0)
    CairoMakie.colgap!(left_gl, 2, 8)
    CairoMakie.colgap!(left_gl, 3, 22)
    CairoMakie.colgap!(left_gl, 4, 22)
    CairoMakie.rowgap!(left_gl, 0)
    # Match the FC and radiative coordinate figures: the inter-row gap is about 13% of a stacked
    # electronic pair.
    CairoMakie.rowgap!(left_gl, 2, 48)
    CairoMakie.rowgap!(left_gl, 4, 48)

    ax_pes.xticks = coordinate_phi_ticks
    CairoMakie.xlims!(ax_pes, minimum(phi), maximum(phi))
    CairoMakie.ylims!(ax_pes, y_min, y_max)

    exp_pos = CairoMakie.lift(ax_pes.scene.viewport) do area
        CairoMakie.Point2f(area.origin[1], area.origin[2] + area.widths[2] + 6)
    end
    CairoMakie.text!(
        fig.scene,
        exp_pos;
        text = L"\times 10^4",
        color = :black,
        fontsize = shared_tick_font,
        align = (:left, :bottom),
    )
    ax_pes.xticklabelsize = shared_tick_font
    ax_pes.yticklabelsize = shared_tick_font
    ax_pes.xtickalign = 0.0
    ax_pes.ytickalign = 0.0
    ax_pes.xticksize = shared_tick_size
    ax_pes.yticksize = shared_tick_size
    ax_pes.xtickwidth = shared_tick_width
    ax_pes.ytickwidth = shared_tick_width
    ax_pes.xticksmirrored = false
    ax_pes.yticksmirrored = false
    ax_pes.spinewidth = shared_tick_width
    ax_pes.xticklabelpad = shared_tick_pad
    ax_pes.yticklabelpad = shared_tick_pad
    ax_pes.xlabelsize = axis_label_font
    ax_pes.ylabelsize = axis_label_font
    ax_pes.titlesize = title_font
    ax_pes.ylabelpadding = 20
    ax_pes.yticklabelpad = 4

    compgrad = CairoMakie.cgrad([deep_red, cool_purple])
    seg_idx = round.(Int, range(1, length(phi); length = n_phi_segments + 1))
    color_edges = range(0.0, 1.0; length = n_color_bins + 1)

    bg_indices = [idx_map[n] for n in bg_levels]
    bg_buckets = [CairoMakie.Point2f[] for _ = 1:n_color_bins]
    for s = 1:n_phi_segments
        i1 = seg_idx[s]
        i2 = seg_idx[s+1]
        phi1 = phi[i1]
        phi2 = phi[i2]

        for k in bg_indices
            f = sum(@view marginal_frac[i1:i2, k]) / (i2 - i1 + 1)
            cb = clamp(searchsortedlast(color_edges, f), 1, n_color_bins)
            E = eps_cm_visible[k]
            push!(bg_buckets[cb], CairoMakie.Point2f(phi1, E))
            push!(bg_buckets[cb], CairoMakie.Point2f(phi2, E))
        end
    end
    for cb = 1:n_color_bins
        isempty(bg_buckets[cb]) && continue
        frac_mid = 0.5 * (color_edges[cb] + color_edges[cb+1])
        c = get(compgrad, clamp(frac_mid, 0, 1))
        CairoMakie.linesegments!(
            ax_pes,
            bg_buckets[cb];
            color = c,
            linewidth = 1.0,
            alpha = 0.22,
            linestyle = :solid,
        )
    end

    for i = 1:3
        n = row_states[i]
        k = idx_map[n]
        E = eps_cm_visible[k]

        for s = 1:n_phi_segments
            i1 = seg_idx[s]
            i2 = seg_idx[s+1]
            frac_s1 = sum(@view marginal_frac[i1:i2, k]) / (i2 - i1 + 1)
            c = get(compgrad, clamp(frac_s1, 0, 1))
            CairoMakie.lines!(
                ax_pes,
                [phi[i1], phi[i2]],
                [E, E];
                color = c,
                linewidth = 8.2,
                alpha = 1.0,
                linestyle = :solid,
            )
        end
    end

    CairoMakie.vlines!(ax_pes, phi_ci; color = (:black, 0.90), linewidth = 5.0, linestyle = :dash)

    CairoMakie.lines!(
        ax_pes,
        phi,
        V00_cm;
        color = CairoMakie.RGBf(0.85, 0.12, 0.12),
        linewidth = 3.5,
        linestyle = :dash,
    )
    CairoMakie.lines!(
        ax_pes,
        phi,
        V11_cm;
        color = CairoMakie.RGBf(0.15, 0.30, 0.85),
        linewidth = 3.5,
        linestyle = :dash,
    )

    CairoMakie.lines!(ax_pes, phi, Vm_cm; color = :black, linewidth = 5.5)
    CairoMakie.lines!(ax_pes, phi, Vp_cm; color = :black, linewidth = 5.5)

    label_phi = minimum(phi) + 0.08 * (maximum(phi) - minimum(phi))
    for i = 1:3
        n = row_states[i]
        k = idx_map[n]
        E = eps_cm_visible[k]
        label_y = i == 1 ? E - 0.012 * (y_max - y_min) : E + 0.015 * (y_max - y_min)
        label_align = i == 1 ? (:left, :top) : (:left, :bottom)
        CairoMakie.text!(
            ax_pes,
            label_phi,
            label_y;
            text = "|$(row_roles[i])⟩",
            color = :black,
            fontsize = annotation_font,
            align = label_align,
        )
    end

    cb_alpha = CairoMakie.Colorbar(
        fig[1, 3];
        colormap = compgrad,
        limits = (0.0, 1.0),
        width = 36,
        label = L"\bar{\alpha}_{S_1}(\phi)",
        ticks = ([0.0, 1.0], ["0", "1"]),
    )
    cb_alpha.ticklabelsize = colourbar_tick_font
    cb_alpha.labelsize = colourbar_label_font
    cb_alpha.spinewidth = shared_tick_width
    cb_alpha.tickwidth = shared_tick_width
    cb_alpha.ticksize = shared_tick_size
    cb_alpha.topspinecolor = :black
    cb_alpha.bottomspinecolor = :black
    cb_alpha.leftspinecolor = :black
    cb_alpha.rightspinecolor = :black

    CairoMakie.colsize!(fig.layout, 1, CairoMakie.Relative(0.30))
    CairoMakie.colsize!(fig.layout, 2, CairoMakie.Relative(0.67))
    CairoMakie.colsize!(fig.layout, 3, CairoMakie.Fixed(36))
    CairoMakie.colgap!(fig.layout, 1, -50)
    CairoMakie.colgap!(fig.layout, 2, 22)

    mkpath(dirname(outpath))
    CairoMakie.save(outpath, fig)
    png_path = replace(outpath, r"\.pdf$" => ".png")
    CairoMakie.save(png_path, fig; px_per_unit = 0.5)

    println("Saved figure: ", outpath)
    println("Saved PNG preview: ", png_path)
    println("Conical intersections at phi = ", round.(phi_ci; digits = 2), " deg")
    println("CI energies: ", round.(E_ci; digits = 1), " cm^-1")
    println("Representative states [U, C, L]: ", row_states)
    println(
        "Representative energies: ",
        round.([eps_cm_visible[idx_map[n]] for n in row_states]; digits = 1),
        " cm^-1",
    )
    println("PES axis ceiling: ", round(y_max; digits = 1), " cm^-1")
    println("x range: ", round(minimum(x); digits = 3), " to ", round(maximum(x); digits = 3))
    println("y range: ", round(y_min; digits = 0), " to ", round(y_max; digits = 0), " cm^-1")
    return fig
end

root = get(ENV, "MASH_BR_RUN_ROOT", dirname(@__DIR__))
derived = joinpath(root, "output/paper/derived")
npzpath = joinpath(derived, "figure2_plot_data.npz")
if !isfile(npzpath) && isdir(derived)
    # Identify a saved eigenstructure payload by its contents when its filename differs.
    candidates = filter(readdir(derived; join=true)) do path
        isfile(path) && endswith(path, "_plot_data.npz") &&
            haskey(NPZ.npzread(path, ["visible_levels"]), "visible_levels")
    end
    length(candidates) == 1 && (npzpath = only(candidates))
end
outdir = get(ENV, "FIGURE_OUTPUT_DIR", joinpath(root, "output/paper/figures"))
outpath = joinpath(outdir, "fig2.pdf")

plot_panel_from_npz(npzpath; outpath = outpath)
