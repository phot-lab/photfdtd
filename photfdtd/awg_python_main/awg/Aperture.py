from .Waveguide import Waveguide

class Aperture(Waveguide):
	"""
	Represents a waveguide cross section to query normal modes and calculate
	overlap for but coupling.
	"""
	def __init__(self,**kwargs):
		super().__init__(**kwargs)
