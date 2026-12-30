import sys, os
import types
import math
import matplotlib.pyplot as plt
import numpy as np
import scipy as sc
from scipy.integrate import trapezoid
from scipy.optimize import brentq
from scipy.special import hankel2
from scipy.constants import physical_constants

_Z0 = physical_constants["characteristic impedance of vacuum"][0]
import cmath




def clamp(x,a,b):
    """
    Limit x value within [a,b] range
    """
    return min(max(x,a),b)

def step(x): # take only list or arrays
    """
    Unit step function.
    """
    return 1- np.double(x < 0)

def rect(x):
    """
    Return a rectangle function.
    """
    # Symmetric evaluation for points that differ from an endpoint by
    # roundoff in a centred linspace.
    return np.asarray(np.abs(x) <= .5 + 8*np.finfo(float).eps, dtype=float)
### length of float and integer are not defined ###

def sinc(x):
    """Normalized sinc sin(pi*x)/(pi*x), with the removable singularity filled."""
    return np.sinc(x)

def fpower(x,Ex,Hy = [],Ey = [],Hx = []):
    """
    Calculate the field optical power.
    计算光场的功率。

    参数：
    x  : ndarray  - 空间坐标数组
    Ex : ndarray  - x 方向的电场分量
    Hy : ndarray  - y 方向的磁场分量（可选）
    Ey : ndarray  - y 方向的电场分量（可选）
    Hx : ndarray  - x 方向的磁场分量（可选）

    返回：
    float - 计算得到的光学功率

    """
    if (len(Ey) != 0) and (len(Hx) != 0): # 如果提供了 Ey 和 Hx，使用完整的 Poynting 矢量计算功率
        Sz = 1/2 * np.real(Ex*np.conj(Hy)-Ey*np.conj(Hx))# Poynting 矢量的 z 分量
        return trapezoid(Sz,x) # 对空间进行积分，得到总功率
    elif len(Hy) != 0:
        Sz = .5*np.real(Ex*np.conj(Hy))
        return trapezoid(Sz,x)
    else:
        return trapezoid(np.abs(Ex)**2,x)

def pnorm(x, Ex, Hy=(), Ey=(), Hx=()):
    """Normalize a scalar amplitude or transverse phasor pair to unit power."""
    if bool(len(Ey)) != bool(len(Hx)) or (len(Ey) and not len(Hy)):
        raise ValueError("For vector normalization provide Ex, Hy, Ey and Hx")
    fields = (Ex, Hy, Ey, Hx) if len(Ey) else (Ex, Hy) if len(Hy) else (Ex,)
    power = fpower(x, *fields)
    if power <= 0 or not np.isfinite(power):
        raise ValueError("Expected a field with finite positive power")
    values = tuple(np.asarray(a)/np.sqrt(power) for a in fields)
    return values[0] if len(values) == 1 else values


def mat_prod(a, ma1,ma2):
    """
    Multiplication of multiple dimension array.

    a   - array of final dimension
    ma1 - first array  (mxn)
    ma2 - second array (nxn)
    """
    for i in range(len(a)):
        for j in range(len(a[i])):
            a[i][j] = ma1[i]*ma2[j]
    return a


def list_to_array(lst,dtype = complex):
    """
    Transform Python list to numpy array.
    """
    if len(lst) <= 2 or type(lst[0]) not in [int, float]:
        return np.array(list(lst))
    new_list = np.zeros(len(lst),dtype = dtype)
    for i,j in enumerate(lst):
        new_list[i] += j
    return new_list


def _real_index(material, wavelength):
    if callable(material):
        material = material(wavelength)
    elif hasattr(material, "index") and not isinstance(material, (tuple, list)):
        material = material.index(wavelength)
    n = np.asarray(material).item()
    if not np.isfinite(n) or np.imag(n) != 0 or np.real(n) <= 0:
        raise ValueError("Scalar AWG modes require real positive refractive indices")
    return float(np.real(n))


def slabindex(lmbda0,t,na,nc,ns,**kwargs):
    """ Slabkwargsdex Guided mode effective index of planar waveguide.

    DESCRIPTION:
    Solves for the TE (or TM) effective index of a 3-layer slab waveguide
              na          y
      ^   ----------      |
      t       nc          x -- z
      v   ----------
              ns

      with propagation in the +z direction

    INPUT:
    lambda0 - freespace wavelength
    t  - core (guiding layer) thickness
    na - cladding index (number|function)
    nc - core index (number|function)
    ns - substrate index (number|function)

    OPTIONS:
    Modes - max number of modes to solve
    Polarisation - one of 'TE' or 'TM'

    OUTPUT:

    neff - vector of indexes of each supported mode

    NOTE: it is possible to provide a function of the form n = lambda lambda0: func(lambda0) for
    the refractive index which will be called using lambda0."""

    neff = []# 存储最终的有效折射率

    if "Modes" not in kwargs.keys():# 如果没有指定模式数目，则默认为无穷大（即求解所有模式）
        kwargs["Modes"] = np.inf

    if "Polarisation" not in kwargs.keys():# 如果没有指定偏振类型，则默认为"TE"
        kwargs["Polarisation"] = "TE"


    na, nc, ns = (_real_index(m, lmbda0) for m in (na, nc, ns))

    # At each branch h*t = atan(p/h) + atan(q/h) + m*pi is monotone
    # in neff. TM uses the dielectric-weighted normal derivative.
    pol = kwargs["Polarisation"].upper()
    if pol not in ("TE", "TM") or lmbda0 <= 0 or t < 0:
        raise ValueError("Require TE or TM, positive wavelength and nonnegative thickness")
    low = max(na, ns)
    if nc <= low or not t:
        return []
    k = 2*np.pi/lmbda0
    def phase(index):
        h = math.sqrt(max(0., nc**2-index**2))
        value = k*t*h
        for clad in (ns, na):
            decay = math.sqrt(max(0., index**2-clad**2))
            if pol == "TM":
                decay *= (nc/clad)**2
            value -= math.atan2(decay, h)
        return value

    nmax = min(kwargs["Modes"], math.ceil(phase(low)/np.pi))
    for m in range(int(nmax)):
        def residual(beta):
            return phase(beta)-m*np.pi
        n = brentq(residual, low, nc, xtol=1e-14)
        if low < n < nc:
            if abs(residual(n)) > 1e-7:
                raise ArithmeticError("Slab mode is too close to cutoff for reliable evaluation")
            neff.append(n)
    return neff


def slabmode(lmbda0,t,na,nc,ns,**kwargs):
    """Slab_mode  Guided mode electromagnetic fields of the planar waveguide.Slab_mode  解决平面波导的导模电磁场问题。

    DESCRIPTION:
      solves for the TE (or TM) mode fields of a 3-layer planar waveguide解决3层平面波导的TE（或TM）模场问题

              na          y
      ^   ----------      |
      t       nc          x -- z
      v   ----------
              ns

      with propagation in the +z direction 在+z方向传播

    INPUT:
    lambda0   - simulation wavelength (freespace)仿真波长（自由空间）
    t         - core (guiding layer) thickness核心（导光层）厚度
    na        - top cladding index (number|function)
    nc        - core layer index (number|function)
    ns        - substrate layer index (number|function)
    y (optional) - provide the coordinate vector to use提供用于计算的坐标向量

    OPTIONS:
    Modes - max number of modes to solve最大求解模式数量
    Polarisation - one of 'TE' or 'TM'
    Limits - coordinate range [min,max] (if y was not provided)坐标范围[min, max]（如果没有提供y坐标）
    Points - number of coordinate points (if y was not provided)坐标点数（如果没有提供y坐标）

    OUTPUT:
    y - coordinate vector坐标向量
    E,H - all x,y,z field components, ex. E(<y>,<m>,<i>), where m is the mode
      number, i is the field component index such that 1: x, 2: y, 3:z所有x、y、z场分量，例：E(<y>,<m>,<i>)，
      其中m是模式编号，i是场分量索引，1: x, 2: y, 3: z

    NOTE: it is possible to provide a function of the form n = lambda lambda0: func(lambda0) for
    the refractive index which will be called using lambda0."""

    n0 = _Z0

    _in = kwargs
    if "y" not in _in.keys():
        _in["y"] = []

    if "Modes" not in kwargs.keys():
        kwargs["Modes"] = np.inf
    if "Polarisation" not in _in.keys():
        _in["Polarisation"] = "TE"

    if "Range" not in _in.keys():
        _in["Range"] = [-3*t,3*t]
    if "points" not in _in.keys():
        _in["points"] = 100
    # 如果折射率是函数类型，则计算折射率
    na, nc, ns = (_real_index(m, lmbda0) for m in (na, nc, ns))
    # 如果没有提供y坐标，则自动生成坐标
    y = np.asarray(_in["y"] if np.size(_in["y"]) and _in["y"] is not None else
                   np.linspace(*_in["Range"], _in["points"]), dtype=float)
    te = _in["Polarisation"].upper() == "TE"
    neff = slabindex(lmbda0, t, na, nc, ns, Modes=_in["Modes"], Polarisation=_in["Polarisation"])
    E = np.zeros((len(y), len(neff), 3), dtype=complex)
    H = np.zeros_like(E)
    k0 = 2*np.pi/lmbda0
    # Both interfaces use the inner sample convention. A translated
    # coordinate may land a few ulps to either side of the exact edge.
    tol = 16*np.finfo(float).eps*max(abs(y).max(), t)
    left, right = y < -t/2-tol, y > t/2+tol
    eps = np.where(left, ns, np.where(right, na, nc))**2
    for m, index in enumerate(neff):
        p = k0*np.sqrt(index**2 - ns**2)
        h = k0*np.sqrt(nc**2 - index**2)
        q = k0*np.sqrt(index**2 - na**2)
        phi = np.arctan2(p if te else (nc/ns)**2*p, h)
        arg = h*(y+t/2) - phi
        value = np.cos(arg)
        derivative = -h*np.sin(arg)
        value[left] = np.cos(phi)*np.exp(p*(y[left]+t/2))
        value[right] = np.cos(h*t-phi)*np.exp(-q*(y[right]-t/2))
        derivative[left] = p*value[left]
        derivative[right] = -q*value[right]
        # exp(+i omega t - i beta z)
        if te:
            E[:, m, 0] = value
            H[:, m, 1] = index*value/_Z0
            H[:, m, 2] = -1j*derivative/(k0*_Z0)
        else:
            H[:, m, 0] = -value/_Z0
            E[:, m, 1] = index*value/eps
            E[:, m, 2] = -1j*derivative/(k0*eps)
    return E, H, y, neff


def wgindex(lmbda0,w,h,t,na,nc,ns,**kwargs):
    """Effective index method for guided modes in arbitrary waveguide有效折射率方法用于任意波导中的导模

    DESCRIPTION:
      solves for the TE (or TM) effective index of an etched waveguide
      structure using the effectice index method.使用有效折射率方法计算刻蚀波导结构中TE（或TM）模式的有效折射率。

    USAGE:
      - get effective index for supported TE-like modes:获取支持的TE模式有效折射率:
      neff = eim_index(1.55, 0.5, 0.22, 0.09, 1, 3.47, 1.44)

                 |<   w   >|
                  _________           _____
                 |         |            ^
     ___    _____|         |_____
      ^                                 h
      t
     _v_    _____________________     __v__

             II  |    I    |  II

    INPUT:
    lambda0   - free-space wavelength
    w         - core width
    h         - slab thickness
    t         - slab thickness
                  t < h  : rib waveguide
                  t == 0 : rectangular waveguide w x h
                  t == h : uniform slab of thickness t
    na        - (top) oxide cladding layer material index (上)氧化物包层材料折射率
    nc        - (middle) core layer material index(中)芯层材料折射率
    ns        - (bottom) substrate layer material index(下)衬底材料折射率

    OPTIONS:
    Modes - number of modes to solve模式数目
    Polarisation - one of 'TE' or 'TM'模式的偏振，可以是'TE'或'TM'

    OUTPUT:
    neff - TE (or TM) mode index (array of index if multimode)TE（或TM）模式的有效折射率（若为多模，则为折射率的数组）

    NOTE: it is possible to provide a function of the form n = lambda lambda0: func(lambda0) for
    the refractive index which will be called using lambda0."""


    _in = kwargs
    if "Modes" not in _in.keys():# 如果没有指定模式数目，则默认为无穷大
        _in["Modes"] = np.inf

    if "Polarisation" not in _in.keys():# 如果没有指定偏振类型，则默认为"TE"
        _in["Polarisation"] = "TE"


    na, nc, ns = (_real_index(m, lmbda0) for m in (na, nc, ns))



    t = clamp(t,0,h)# 确保t的值不超过h

    neff_I = slabindex(lmbda0,h,na,nc,ns,Modes = _in["Modes"], Polarisation = _in["Polarisation"])# 计算第一部分（如果波导为脊波导，计算厚度h时的折射率）

    if t == h:# 如果t等于h，返回第一部分的结果
        return neff_I
    if t > 0:
        neff_II = slabindex(lmbda0,t,na,nc,ns,Modes = _in["Modes"],Polarisation = _in["Polarisation"]) # 如果t大于0，计算第二部分（厚度为t的波导折射率）
    else:
        neff_II = na #如果t小于0，则第二部分的折射率为na（上包层折射率）
    # 如果 neff_II 是一个 float，转换成列表
    if np.isscalar(neff_II):
        neff_II = [neff_II]*len(neff_I)

    neff = [] #存储最终结果的列表

    if _in["Polarisation"].upper() in "TE":# 如果偏振类型是TE
        # 遍历第一部分和第二部分的有效折射率，计算最终的TE模式有效折射率
        for m in range(min(len(neff_I),len(neff_II))):
            n = slabindex(lmbda0,w,neff_II[m],neff_I[m],neff_II[m],Modes = _in["Modes"],Polarisation = "TM")
            neff.extend(i for i in n if i > max(ns,na))# 仅保留大于衬底和包层折射率的模式
    else: # 如果偏振类型是TM，执行相同的计算，只是偏振类型改为"TE"
        for m in range(min(len(neff_I),len(neff_II))):
            n = slabindex(lmbda0,w,neff_II[m],neff_I[m],neff_II[m],Modes = _in["Modes"],Polarisation = "TE")
            neff.extend(i for i in n if i > max(ns,na))
    neff.sort(reverse=True)
    return neff[:int(_in["Modes"])] if np.isfinite(_in["Modes"]) else neff


def wgmode(lmbda0,w,h,t,na,nc,ns,**kwargs):
    """	eim_mode   Solve 2D waveguide cross section by effective index method.使用有效折射率方法求解2D波导横截面模式。

    This function solves for the fundamental TE (or TM) mode fields using
    effective index method.此函数使用有效折射率方法计算基本的TE（或TM）模式场。

                 |<   w   >|
                  _________           _____
                 |         |            ^
     ___    _____|         |_____
      ^                                 h
      t
     _v_    _____________________     __v__

             II  |    I    |  II

    INPUT:
    lambda    - free space wavelength
    w         - core width
    h         - core thickness
    t         - slab thickness
                  t < h  : rib waveguide脊型波导
                  t == 0 : rectangular waveguide w x h矩形波导w x h
                  t == h : uniform slab of thickness t均匀薄膜，厚度为 t
    na        - (top) oxide cladding layer index of refraction（上）氧化物包层折射率
    nc        - (middle) core layer index of refraction（中）核心层折射率
    ns        - (bottom) substrate layer index of refraction（下）衬底层折射率
    x (optional) - provide the x coordinate vectors提供 x 坐标向量

    OPTIONS:
    Polarisation - one of 'TE' or 'TM'
    Limits - limits for autogenerated coordinates自动生成坐标的范围
    Points - number of points for autogenerated coordinates自动生成坐标的点数

    OUTPUT:
    E, H  - cell array of x, y and z field components such that E = {Ex, Ey, Ez}.包含 x、y 和 z 电场分量的数组，E = {Ex, Ey, Ez}
    x     - coordinate vector坐标向量
    neff  - effective index of the modes solved求解出的有效折射率

    NOTE: it is possible to provide a function of the form n = lambda lambda0: func(lambda0) for
    the refractive index which will be called using lambda0.
    注意：可以提供折射率的函数形式 n = lambda lambda0: func(lambda0)，
    其中 func(lambda0) 会在计算时使用 lmbda0 值来调用。
    """

    t = clamp(t,0,h) # 限制 t 的取值范围

    _in = kwargs.keys()

    if "Polarisation" in _in:# 设置极化类型，如果没有指定则默认为 "TE"
        if kwargs["Polarisation"] in ["TE","te","TM","tm"]:
            Polarisation = kwargs["Polarisation"]
    else:
        Polarisation = "TE"
    # 获取坐标范围和采样点数（默认x为[-3w，3w],point默认100）
    Xrange = kwargs["XRange"] if "XRange" in _in else [-3*w,3*w]
    Points = kwargs["Points"] if "Points" in _in else 100
    x = kwargs["x"] if "x" in _in else np.linspace(Xrange[0],Xrange[1],Points)
    # 如果折射率是函数类型，则调用它以获取具体的折射率值
    na, nc, ns = (_real_index(m, lmbda0) for m in (na, nc, ns))


    ni1 = np.zeros(len(x),dtype =complex)# 初始化折射率数组
    # 根据极化类型计算电场和磁场
    if Polarisation.upper() in "TE":
        neff = wgindex(lmbda0,w,h,t,na,nc,ns,Polarisation = "TE",Modes = 1)[0]# TE模式：计算有效折射率

        n_I = slabindex(lmbda0,h,na,nc,ns,Polarisation = "TE",Modes = 1)[0]# 计算上层和核心层的折射率

        if t > 0 :# 如果 t > 0，计算薄膜层的折射率
            n_II = slabindex(lmbda0,t,na,nc,ns,Polarisation = "TE",Modes = 1)[0]
        else:
            n_II = na
        # 求解模式
        # print(_in)
        # print("x:", x)
        [Ek,Hk,_,_] = slabmode(lmbda0,w,n_II,n_I,n_II, Polarisation = "TM", y = x, Modes = 1)
        #print(Hk)
        # 归一化电场
        f = max(Ek[:,0,1])
        Ex = Ek[:,0,1]/f
        Hy = -Hk[:,0,0]/f
        Hz = -Hk[:,0,2]/f
        # 返回电场和磁场
        E = (Ex, ni1, Ek[:,0,2]/f)
        H = (ni1,Hy,Hz)

    else:# TM模式
        neff = wgindex(lmbda0,w,h,t,na,nc,ns,Polarisation = "TM",Modes = 1)[0]

        n_I = slabindex(lmbda0,h,na,nc,ns,Polarisation = "TM",Modes = 1)[0]

        if t > 0 :
            n_II = slabindex(lmbda0,t,na,nc,ns,Polarisation = "TM",Modes = 1)[0]
        else:
            n_II = na

        [Ek,Hk,_,_] = slabmode(lmbda0,w,n_II,n_I,n_II, Polarisation = "TE")

        Ey = Ek[:,0,0]
        Ez = Ek[:,0,2]
        Hx = -Hk[:,0,1]

        E = (ni1,Ey,Ez)
        H = (Hx, ni1, -Hk[:,0,2])



    return E,H,x,neff



def diffract(lmbda,ns,ui,xi,xf,zf, method = "rs"):
    """
    One dimensional Rayleigh-Sommerfeld diffraction integral calculation.一维瑞利-索末菲尔德衍射积分计算。
    This function numerically solves the Rayleigh-Sommerfeld integral from an
    input field vector at z=0 to an output coordinate (xf,zf) in the x-z plane.该函数通过数值计算瑞利-索末菲尔德积分，从z=0(xi,0)的输入场ui到x-z平面(xf, zf)的输出场uf

    INPUT:

      lambda - propagation wavelength
      ui - input plane complex amplitude输入平面复振幅
      xi - input plane coordinate vector输入平面坐标向量
      xf - output plane coordinate (single or vector of coordinates)输出平面坐标（可以是单点或向量）
      zf - propagation distance between input/output planes输入与输出平面之间的传播距离

    OUTPUT:

      uf - output plane field amplitude输出平面的场振幅
      xf - output plane coordinate (single or vector of coordinates)输出平面的坐标（可以是单点或向量）

    NOTE: uses retarded phase convention: exp(-1j*k*z)该函数使用延迟相位约定：exp(-1j*k*z)
    """
    xi, ui = np.asarray(xi, float), np.asarray(ui, complex)
    xf = np.atleast_1d(np.asarray(xf, float))
    zf = np.broadcast_to(np.asarray(zf, float), xf.shape)
    if (xf.ndim != 1 or xi.ndim != 1 or xi.size < 2 or xi.shape != ui.shape or
            np.any(np.diff(xi) <= 0) or np.any(zf <= 0) or lmbda <= 0 or method not in ("rs", "fr")):
        raise ValueError("Require increasing xi, positive z and wavelength, and method rs or fr")
    ns = _real_index(ns, lmbda)
    k = 2*np.pi*ns/lmbda
    uf = np.empty(xf.size, dtype=complex)
    for i, (x, z) in enumerate(zip(xf, zf)):
        if method == "rs":
            # Normal derivative of the outgoing 2D Green function. A line
            # integral requires the Hankel kernel, not the 3D point kernel.
            r = np.hypot(xi-x, z)
            kernel = -.5j*k*z/r*hankel2(1, k*r)
        else:
            kernel = np.sqrt(1j*ns/(lmbda*z))*np.exp(-1j*k*(z + (xi-x)**2/(2*z)))
        uf[i] = trapezoid(ui*kernel, xi)
    return uf, xf


def overlap(x,u,v,hu = None,hv = None):
    """
    DESCRIPTION:
       Computes the overlap integral in 1D with or without the H field.
       计算一维重叠积分（overlap integral），用于计算两个场之间的功率耦合效率，
       可选地考虑磁场分量。

     INPUTS:
       x - coordinate vector坐标向量
       u - incident field (electric)入射电场（electric field）
       v - outgoing field (electric)输出电场（electric field）
       Hu - (optional) corresponding incident magnetic field（可选）对应的入射磁场（magnetic field）
       Hv - (optional) corresponding outgoing magnetic field（可选）对应的输出磁场（magnetic field）

     OUTPUT:
       t - Power coupling efficiency功率耦合效率
    """
    if (hu is None) != (hv is None):
        raise ValueError("Supply either both magnetic fields or neither")
    if hu is None:
        hu, hv = u, v
    uu = trapezoid(u*np.conj(hu), x)
    vv = trapezoid(v*np.conj(hv), x)
    uv = trapezoid(u*np.conj(hv), x)
    vu = trapezoid(v*np.conj(hu), x)
    if min(uu.real, vv.real) <= 0 or not np.isfinite([uu,vv,uv,vu]).all():
        raise ValueError("Fields must have positive finite power")
    return abs((uv*vu/uu).real / vv.real)


def gmode(lmbda,W,H,nclad,ncore,**kwargs):  # Empirical scalar Gaussian envelope
    _in = kwargs.keys()
    # 如果传入了 x，则使用传入的 x，否则使用默认生成的空数组
    x = kwargs["x"] if "x" in _in else []
    # 获取 Limits 参数（x 坐标的计算范围，默认为 [-3*W, 3*W]）
    Limits = kwargs["Limits"] if "Limits" in _in else [-3*W,3*W]
    points = kwargs["points"] if "points"in _in else 100#x 坐标的离散点数，默认为 100
    VCoef = kwargs["VCoef"] if "VCoef" in _in else [0.337,0.650]#模式系数，默认为 [0.337, 0.650]
    if len(x) == 0:# 如果 x 为空，生成默认的 x 坐标
        x = np.linspace(Limits[0],Limits[1], points)

    # define central location of x      x is numpy array    ray
    x0 = 1/2 * (x[-1]+x[0])#高斯分布的中心位置
    #新代码，计算高斯场
    V = 2*np.pi*W/lmbda * np.sqrt(ncore**2 - nclad**2)
    #计算束腰半径w0
    w=W*(0.321+2.1*V**(-3/2)+4*V**(-6))
    h=H*(0.321+2.1*V**(-3/2)+4*V**(-6))

    # 计算折射率
    n = (nclad + ncore)/2



    #修改后的代码：理论上EX,HY为非零值，其他分量为0
    Ex = (2 / (np.pi * w**2))**(1 / 4) * np.exp(-(x-x0)**2 / w**2) + 0j  # TE mode: Ex is non-zero      ray
    Ey = np.zeros_like(x, dtype=complex)  # TE mode: Ey = 0
    Ez = np.zeros_like(x, dtype=complex)  # TE mode: Ez = 0



    Hx = np.zeros_like(x, dtype=complex)  # TE mode: Hx = 0
    Hy = n/_Z0 * Ex
    Hz = np.zeros_like(x, dtype=complex)  # TE mode: Hz = 0

    # # Combine electric and magnetic field components into tuples
    E = (Ex, Ey, Ez)
    H = (Hx, Hy, Hz)



    return E,H,x



