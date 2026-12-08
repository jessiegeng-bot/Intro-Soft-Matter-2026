"""数值检验移动接触线的 Cox–Voinov 定律，并生成 contact_line.png。
运行：python contact_line.py
依赖：python -m pip install numpy reportlab pypdfium2 pillow
"""
from pathlib import Path

import numpy as np

K = 0.01
MODELS = ("Navier slip", "Inverse-linear slip")


def integral(x, y):
    """从第一个网格点起累计积分，支持降序网格。"""
    steps = np.diff(x) * (y[:-1] + y[1:]) / 2
    return np.r_[0.0, np.cumsum(steps)]


def solve(model, xmin=1e-10, xmax=1e12, points=60001):
    """X=x/λ，H=h/λ。返回 X、H'、H''；两种滑移模型取相同 λ。"""
    X = np.geomspace(xmin, xmax, points)
    H = X.copy()
    for _ in range(100):
        if model == "Navier slip":
            D = H**2 + 3*H
        elif model == "Inverse-linear slip":
            D = H**2 + 3
        else:
            raise ValueError(model)
        # H'''=-K/D，从右向左积分，满足 H''(Xmax)=0。
        curvature = integral(X[::-1], (-K/D)[::-1])[::-1]
        slope = 1 + integral(X, curvature)
        next_H = xmin + integral(X, slope)
        if np.max(np.abs(next_H/H - 1)) < 1e-12:
            return X, slope, curvature
        H = next_H
    raise RuntimeError("迭代未收敛")


def measure(X, slope, curvature):
    """斜率拟合不预设理论值；局部导数直接由边值解计算。"""
    cube = slope**3
    rate = 3*X*slope**2*curvature  # d(H'^3)/d ln X
    fit = (X >= 1e4) & (X <= 1e6)
    fitted_rate = np.polyfit(np.log(X[fit]), cube[fit], 1)[0]
    cube_at_1e4 = np.interp(np.log(1e4), np.log(X), cube)
    return cube, rate, fitted_rate, cube_at_1e4


def make_figure(results, path):
    """用同一组边值解绘图。排版使用 ReportLab，两幅图均采用对数横坐标。"""
    from reportlab.graphics import renderPDF
    from reportlab.graphics.charts.lineplots import LinePlot
    from reportlab.graphics.shapes import Drawing, Line, Rect, String
    from reportlab.lib.colors import HexColor, white
    import pypdfium2 as pdfium

    fig = Drawing(790, 350)
    fig.add(Rect(0, 0, 790, 350, fillColor=white, strokeColor=None))
    ink, muted, grid, shade, blue, red = map(
        HexColor, ("#173044", "#506575", "#d9e2e6", "#eaf2f4", "#116582", "#c55529")
    )

    def label(x, y, text, size=10, color=ink, bold=False, anchor="start"):
        font = "Helvetica-Bold" if bold else "Helvetica"
        fig.add(String(x, y, text, fontName=font, fontSize=size,
                       fillColor=color, textAnchor=anchor))

    def line(x1, y1, x2, y2, color, width=1, dash=None):
        fig.add(Line(x1, y1, x2, y2, strokeColor=color, strokeWidth=width,
                     strokeDashArray=dash))

    label(25, 314, "Moving contact line: two slip laws, one logarithmic growth rate", 20, bold=True)
    for x, name, color, dash in [(26, MODELS[0], blue, None), (151, MODELS[1], red, [5, 3])]:
        line(x, 288, x+22, 288, color, 2, dash)
        label(x+28, 285, name)
    fig.add(Rect(312, 283, 15, 10, fillColor=shade, strokeColor=None))
    label(334, 285, "Fit interval")
    label(765, 285, "K = 0.01", color=muted, anchor="end")

    panels = [
        (60, "A   Local slope cubed", "s³,   s = dh/dx",
         (0.99, 1.45), [1.0, 1.1, 1.2, 1.3, 1.4]),
        (458, "B   Growth per unit of log distance", "d(s³) / d ln X",
         (0.0, 0.035), [0, 0.01, 0.02, 0.03]),
    ]
    bottom, height, width = 61, 155, 294
    exponents = np.linspace(-2, 6, 620)
    for j, (left, title, axis_label, (lo, hi), ticks) in enumerate(panels):
        label(left, 247, title, 15, bold=True)
        label(left, 226, axis_label, 10, color=muted)
        fig.add(Rect(left+0.75*width, bottom, 0.25*width, height,
                     fillColor=shade, strokeColor=None))
        for value in ticks:
            ypos = bottom + height * (value-lo)/(hi-lo)
            line(left, ypos, left+width, ypos, grid, 0.6)
            label(left-8, ypos-3, f"{value:.1f}" if j == 0 else f"{value:.2f}",
                  color=muted, anchor="end")
        for power in (-2, 0, 2, 4, 6):
            xpos = left + width * (power+2)/8
            line(xpos, bottom, xpos, bottom-4, muted, 0.6)
            label(xpos-2, bottom-16, "10", 10, color=muted, anchor="middle")
            label(xpos+4, bottom-12, str(power), 7, color=muted)
        line(left, bottom, left+width, bottom, muted, 0.7)
        if j == 1:
            ypos = bottom + height*(3*K-lo)/(hi-lo)
            line(left, ypos, left+width, ypos, muted, 1, [2, 3])
            label(left+7, ypos+6, "Theory  0.030", color=muted)
        chart = LinePlot()
        chart.x, chart.y, chart.width, chart.height = left, bottom, width, height
        for axis, limits in [(chart.xValueAxis, (-2, 6)), (chart.yValueAxis, (lo, hi))]:
            axis.valueMin, axis.valueMax = limits
            axis.visible = False
        chart.data = []
        for i, model in enumerate(MODELS):
            X, cube, rate = results[model]
            values = np.interp(exponents, np.log10(X), (cube, rate)[j])
            chart.data.append(list(zip(exponents, values)))
            chart.lines[i].strokeColor = (blue, red)[i]
            chart.lines[i].strokeWidth = 2.2
        chart.lines[1].strokeDashArray = [5, 3]
        chart.reversePlotOrder = False
        fig.add(chart)
        label(left+width/2, 22, "Distance  X = x / λ", 11, anchor="middle")

    with pdfium.PdfDocument(renderPDF.drawToString(fig)) as doc:
        doc[0].render(scale=2.5).to_pil().save(path)


def main():
    results = {}
    print("Model                fitted rate    [h'(x)]³ at x/λ = 10⁴")
    for model in MODELS:
        X, slope, curvature = solve(model)
        cube, rate, fitted, at_1e4 = measure(X, slope, curvature)
        results[model] = X, cube, rate
        print(f"{model:20s} {fitted:.8f}     {at_1e4:.6f}")
    print(f"Theoretical rate     {3*K:.8f}")
    make_figure(results, Path(__file__).with_name("contact_line.png"))


if __name__ == "__main__":
    main()
