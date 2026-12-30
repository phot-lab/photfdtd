import os
import numpy as np
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt


class Index:
    """
    从折射率库中读取某一材料的折射率数据，分段线性插值，并绘制和保存图像
    复折射率n' = n + ik，k又称消光系数
    file: .csv文件
    目前折射率库的规范是：第一列wl，第二列n，第三列wl，第四列k（有些材料k=0，因此只有前两列）
    为什么第三列也是wl？因为对于有些材料（比如H2O），k的波长与n的波长范围不一样
    """

    def __init__(self,
                 material: str = 'Si',
                 data=None,
                 ):
        self.material = material
        current_directory = os.path.dirname(os.path.abspath(__file__))
        self.file = os.path.join(current_directory, "materials", f"{material}.csv")
        self.data = data
        self.fit_function_Reindex = None
        self.fit_function_Imindex = None
        self.fit()

    def fit(self):
        # 打开CSV文件并读取数据
        if self.data is None:
            self.data = np.genfromtxt(self.file, delimiter=',', skip_header=1)

        values = np.asarray(self.data, dtype=float)
        if values.ndim != 2 or values.shape[1] not in (2, 4):
            raise ValueError("Expected columns wavelength,n[,wavelength,k] in µm")

        def column(start):
            x, y = values[:, start:start+2].T
            keep = ~(np.isnan(x) & np.isnan(y))
            x, y = x[keep], y[keep]
            if (not np.all(np.isfinite(x)) or not np.all(np.isfinite(y))
                    or np.any(x <= 0) or np.any(y < 0)):
                raise ValueError("Invalid passive optical constants")
            wl, inverse, count = np.unique(x, return_inverse=True, return_counts=True)
            if len(wl) < 2:
                raise ValueError("Need at least two distinct wavelengths per column")
            mean = np.bincount(inverse.ravel(), weights=y) / count
            return wl, interp1d(wl, mean, kind="linear", assume_sorted=True, bounds_error=True)

        self.wl_Reindex, self.fit_function_Reindex = column(0)
        if values.shape[1] == 4:
            self.wl_Imindex, self.fit_function_Imindex = column(2)
        else:
            self.wl_Imindex = self.wl_Reindex
            self.fit_function_Imindex = interp1d(self.wl_Reindex, np.zeros_like(self.wl_Reindex),
                                                bounds_error=True)

    def plot(self,
             choice: bool = True,
             filepath: str = ''):
        """
        绘制曲线并保存
        :param choice: True表示绘制n，False表示绘制k （这个参数名起的很随意）
        :param filepath: 图片保存地址
        :return:
        """
        if choice:
            wl = self.wl_Reindex
            fit_function = self.fit_function_Reindex
            ylabel = 'Re(index)'
        else:
            wl = self.wl_Imindex
            fit_function = self.fit_function_Imindex
            ylabel = 'Im(index)'

        # 绘制拟合函数的曲线
        x = np.linspace(wl.min(), wl.max(), 1000)
        y = fit_function(x)

        plt.plot(x, y)
        plt.xlabel('Wavelength (μm)')
        plt.ylabel(ylabel)
        if not filepath:
            from ._paths import new_output_dir
            filepath = new_output_dir("index")
        os.makedirs(filepath, exist_ok=True)
        plt.savefig(fname=os.path.join(filepath, f"wl-{ylabel}.png"))
        plt.show()

    def get_refractive_index(self, wavelength):
        # Unit conversion may put an endpoint a few ulps outside the table.
        um = float(wavelength) * 1e6
        lo = max(self.wl_Reindex[0], self.wl_Imindex[0])
        hi = min(self.wl_Reindex[-1], self.wl_Imindex[-1])
        if not np.isfinite(um) or um < lo - 4*np.spacing(lo) or um > hi + 4*np.spacing(hi):
            raise ValueError(f"Wavelength outside joint n,k interval [{lo}, {hi}] µm")
        um = min(hi, max(lo, um))
        return float(self.fit_function_Reindex(um)), float(self.fit_function_Imindex(um))


if __name__ == "__main__":
    index_Si = Index('Si')
    index_Si.fit()
    index_Si.plot(choice=True,
                  filepath='./')

    # 现在可以用拟合函数得到区域内一个波长下的折射率了
    wavelength_value = 1.6
    refractive_index_value = index_Si.fit_function_Reindex(wavelength_value)
    # k_value = index_Si.fit_function_Imindex(wavelength_value)

    print(refractive_index_value)
