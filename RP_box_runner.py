# from https://radprocess.readthedocs.io/en/latest/subboxes.html running radprocess for subboxes
# # ## This script is used to run the radprocess pipeline on subboxes   [G. Columba]

from radprocess.pipeline.Pipeline import Pipeline
from radprocess.plotting import plot
from radprocess.radmc3d.imaging import image_to_fits
import os
import numpy as np
import local_variables as lv


id = 20
wles_obs = np.array([3.])		# [mm]
npixs = np.array([1630])			# number of pixels for each wavelength ( [2420, 1630, 3806] to match Tung+24 pixelscales)
# main_beam = np.rad2deg( 1.12 * wles_obs *1e-3 / 12	)		# [deg], main beam for ALMA 12m antenna
pixscale = np.array( [9.92063492063492e-06] ) * 140 * 3600	# [AU/pix], to match Tung+24 pixelscales	[1.98412698412698e-06, 9.92063492063492e-06] 1mm and 3/7mm
box_fov = pixscale * npixs				# [AU], fov to match the main beam at 140 pc

views = ['xz']	
scat_phot = int(.5e6)
therm_phot = int(0.1e6)		# only useful for mctherm step (if)
Tdust_ramses = True
scattering_mode = 5

pipe = Pipeline()
cfg = pipe.configparams          # a ConfigParams instance
cfg.polaris.nr_threads = lv.nThreads

cfg.dir.ramses_output = lv.data_prefix + 'output_01440/'
cfg.dir.pipeline_output = lv.resultsdir_prefix + 'validation/'
cfg.imaging.nr_photons_scat = scat_phot
cfg.radmc3d.nphot_scat = scat_phot


def create_mixtures( nbin, a_min=1e-8, a_max=2e-3, fractions=[0.8, 0.1], slope=-3.5, components=['silicate_d03.nk'] ):
	'''
	Create a dictionary of dust mixtures with the desired nbin. 
	fraction: list of mass fractions for each component in the mixture (same len as components).
	components: list of different dust species opacities to be used in each mixtures. 
	'''
	mix = {}
	a_grid = np.logspace( np.log10(a_min), np.log10(a_max), nbin + 1, endpoint=True, dtype=np.float32 )
	# comp_dir = '/home/PERSONALE/gabriele.columba/POLARIS/input/dust_nk/'	# directory containing the dust components opacity files
	
	for i in range(nbin):		# iterate on mixtures
		mix[i] = {}
		for c in range(len(components)):		# iterate on components
			mix[ i ][ c ] = {		
				'path': lv.comp_dir + components[c],	# path to the dust component opacity file + name of component
				'distribution': 'plaw', 	# power-law size distribution
				'fraction': fractions[c], 	# mass fraction 
				'density': 0, 				# using the default density defined in the dust model file
				'amin': a_grid[ i], 		# in [m]
				'amax': a_grid[ i+1], 		# in [m]
				'index': slope, 			# exponent of size distribution
					}
	return mix


# Define the AMR fields you want to extract
cfg.amrsource.rho = True
cfg.amrsource.dustratios = False
cfg.amrsource.vel = False       # velocity (optional)
cfg.amrsource.p = True         	# pressure (optional)
cfg.amrsource.temp = True      	# temperature (requires pressure)

# Simulation parameters
cfg.sim.size_hole_au = 1.0
cfg.sim.facc = 0.1
cfg.sim.use_ramses_Tdust = Tdust_ramses 	# use the RAMSES gas temperature (for dust). (you should skip mctherm later).
cfg.sim.dtogas = 0.01				# dust to gas ratio (if multi-grain=False, maybe deprecable)

cfg.nb_dust = 1		# number of dust species you want !
cfg.sim.arb_dtogas = [0.01]		# ratios for each dust species (only used if multi-grain=True and no dust exists in RAMSES output)
# arb_dtogas must have same length as nb_dust !



# Load RAMSES (Step 1)
# pipe.set_pymsesrc()		# the first time we use different ramses data (for fields extraction)
# pipe.load_ramses()      	# CANNOT be skipped if injecting ad hoc dust bins !


### Step 2: Extract subboxes (around each sink)

# ## RADMC-3D format
# pipe.convert_subboxes(				# this must be run when hole_au is changed
# 	which_rad="radmc", 
# 	box_half_width_au= box_fov.max()/2,
# 	sink_indices= [id-1],
# 	isolation_radius_au= 200,     	# skip sinks closer than 200 AU to a neighbour
# 	min_cells= 1000,              	# select boxes with a minimum of cell numbers.
# 	hole_au= cfg.sim.size_hole_au,	# dig hole around sink (this replaces the value set in the Simulation parameters)
# )

# ## Step 5
# Tung_opacity = lv.comp_dir + 'dustkapscatmat_optool.inp'		# 'dustkappa_diana.inp' , 'dustkapscatmat_optool.inp'

# pipe.prepare_radmc3d_inputs( 
# 	subbox= True, 
# 	dustkappa_files = Tung_opacity,		# dust opacity file in RADMC-3D format
# 	nphot= therm_phot, 		# thermal 
# 	nphot_scat= scat_phot,	# scattering	
# 	n_wavelengths=50, 		# 200 default 
# 	wave_min=0.1, 			# [µm] (match the dustkappa range)
# 	wave_max=30e3, 			# [µm]
# 	scattering_mode=scattering_mode,  	# 0: no scattering, 1: isotropic, 2: anisotropic, 5: full scattering (with polarisation)
# 	scattering_mode_max=5,
# 	# modified_random_walk=True,	# BUG
# 	setthreads=lv.nThreads,
# )

# pipe.run_radmc3d_mctherm( subbox=f'sink_{id :04d}' )		# can be skipped if Tdust_ramses = True


## Step 8: IMAGE RENDERING
T_flag = 'rT' if Tdust_ramses else 'mcT'
sc_flag = f'sc{scattering_mode}'	# 'hole1au'

n = 1
for i in range(len(wles_obs)):	
	for v in range(len(views)):

		im_dirs = pipe.render_radmc3d( "image",
			npix= int(npixs[i] +n),				# +1 to make it odd and centre the source on one pixel (then cut to even size)
			wavelengths_mm= [wles_obs[i]],
			views= [views[v]], 
			fov_au= box_fov[i] + n* pixscale[i],   # [au], fov diameter
			label= f'{wles_obs[i] :1.0f}mm', 	# simple lambda label like "1mm"
			subbox=[ f'sink_{id :04d}'], 
			secondorder=True,					# second order raytracing for smoother image rendering
			)

		radmc_out_path = cfg.dir.pipeline_output + f'radmc3d/images/subboxes/sink_{id :04d}/{wles_obs[i] :1.0f}mm/{views[v]}/image.out'
		fits_path =  os.path.dirname(radmc_out_path) + f'/d{id}_{T_flag}-{sc_flag}.fits'
		image_to_fits( image_path=radmc_out_path, distance_pc=140, fits_path=fits_path, coord="03h10m05s -10d05m30s", overwrite=True)		# convert the RADMC-3D ASCII image to a FITS image

		from comparison import compare_images_Tung, intensity_plot
		intensity_plot( img_fits=fits_path, ptitle=f'd{id}_{views[v]}_{wles_obs[i] :1.0f}mm_2ndorder', savedir=cfg.dir.pipeline_output + f'figures/', margin=120 )
		# compare_images_Tung( new_fits=fits_path, old_fits=None, id=id, wle=wles_obs[i], view=views[v], margin=50 )
		


# # for SED calculation (optional)
# product = "spectrum"		# or "image" or "spectrum", "sed"
# view = "yz"
# label = f'hole1au_{T_flag}'

# sed_dirs = pipe.render_radmc3d( product,
# 	npix= 1000,				# default 100
# 	wavelengths_mm= [ 0.9, 1.3, 3.0, 7.0],		# [mm]
# 	views= [view], 
# 	fov_au= 500,   # [au], fov diameter
# 	label=label, 	# simple lambda label like "1mm"
# 	subbox=[ f'sink_{id :04d}'], 
# 	secondorder=True,					# second order raytracing for smoother image rendering
# 	)


# radmc_out_path = cfg.dir.pipeline_output + f'radmc3d/spectra/subboxes/sink_{id :04d}/{label}/{view}/spectrum.out'

# # Each spectrum.out has a 3-line header and then one row per wavelength. 
# data = np.loadtxt( radmc_out_path, skiprows=3)   # skip format number, nfreq, blank line
# lam_um = data[:, 0]    # wavelength in micron
# flux   = data[:, 1]    # Stokes I flux, as written by RADMC-3D



# quantity = 'intensity'
# for view in views:

# 	fig = plot.subbox_mosaic(		# needs to be adapted for RADMC3D images (not POLARIS)
# 		pipeline_output= cfg.dir.pipeline_output + "radmc3d/",
# 		quantity= quantity,
# 		view=view,
# 		wavelength_idx=0,      # first wavelength
# 		log=True,
# 		cmap="inferno",
# 		figsize=(6, 6),
# 		fontsize=9,
# 		sink_folders= [f'sink_{id :04d}'] #[f"sink_{id+1 :04d}" for id in sinks_IDs]
# 	)

# 	fig.savefig( cfg.dir.pipeline_output + f'{id}_{view}_{quantity}_ISO' + '.pdf', dpi=300, bbox_inches='tight')







# # POLARIS version of pipeline (after Step 1: Load RAMSES)

# # Dust materials.    [either the refractive index tables (.nk files) or the cross-sections (*.dat files) in the POLARIS format]
# dustmix = create_mixtures( nbin=cfg.nb_dust, a_min=1e-9, a_max=1e-5, fractions=[1], slope=-3.5, 
#                           components=['DIANA-dhs_polaris.dat'] )

# cfg.dust.mixtures = dustmix


# # Load RAMSES (Step 1)
# # pipe.set_pymsesrc()		# the first time we use different ramses data (for fields extraction)
# pipe.load_ramses()      # CANNOT be skipped if injecting ad hoc dust bins !


# ## Step 2: Extract subboxes
# # Extract subboxes around each sink

# # POLARIS format
# pipe.convert_subboxes(
# 	which_rad= "polaris",
# 	box_half_width_au= box_fov.max()/2,    # ±500 AU around each sink
# 	isolation_radius_au= 200,     	# skip sinks closer than 200 AU to a neighbour
# 	min_cells= 1000,              	# select boxes with a minimum of cell numbers.
# 	hole_au= cfg.sim.size_hole_au,	# dig hole around sink (this replaces the value set in the Simulation parameters)
# 	sink_indices= [id-1],
# )

# # RADMC-3D format
# pipe.convert_subboxes(
# 	which_rad="radmc", 
# 	box_half_width_au= box_fov.max()/2,
# 	sink_indices= [id-1],
# 	isolation_radius_au= 200,     	# skip sinks closer than 200 AU to a neighbour
# 	min_cells= 1000,              	# select boxes with a minimum of cell numbers.
# 	hole_au= cfg.sim.size_hole_au,	# dig hole around sink (this replaces the value set in the Simulation parameters)
# )

# pipe.convert_to_polaris( )

# pipe.run_polaris_opacity( dust_mixtures=dustmix, mass_fraction=0.01 , n_dust_override=cfg.nb_dust )		# pipeline wrapper for run_opacity() in opacity.py


# pipe.prepare_radmc3d_inputs(	# POLARIS version
# 	subbox= True,
# 	nphot= therm_phot, 		# thermal 
# 	nphot_scat= scat_phot,	# scattering	
# 	n_wavelengths=200, 		# 200 default 
# 	wave_min=0.1, 			# [µm] (match the dustkappa range)
# 	wave_max=30e3, 			# [µm]
# 	scattering_mode=1,  	# 0: no scattering, 1: isotropic, 2: anisotropic, 3: full scattering (no polarisation)
# 	scattering_mode_max=1,
# 	# modified_random_walk=True,	# BUG
# 	setthreads=lv.nThreads,
# )

# pipe.run_radmc3d_mctherm( subbox=f'sink_{id :04d}' )

# pipe.merge_temperature( subbox=f'sink_{id :04d}' )		# can be skipped if you render with RADMC3D


# The fov_au parameter sets the field of view in AU. 
# It should match the box_au used for the RADMC-3D regrid so that density and intensity maps are directly comparable. 
# The image is automatically centered on the sink via the POLARIS detector shift.

# #for i in range(len(wles_obs)):	# bisogna cambiare il nome dell'output polaris per ogni wavelength, altrimenti sovrascrive il file di output
# i = 0
# pipe.render_images(		# POLARIS version
# 	dust_mixtures= dustmix,
# 	npix= npixs[i],
# 	distance_pc= 140.0,
# 	wavelengths_mm= [wles_obs[i]],
# 	views= views,
# 	subbox=[ f'sink_{id :04d}'],
# 	label= f'{wles_obs[i] :1.0f}mm', 	# simple lambda label like "1mm"
# 	fov_au= box_fov[i],     		# diameter
# 	polaris_binary= lv.polaris_binary,
# 	write_midplanes= False,
# 	# polaris_cmd = 'CMD_DUST_EMISSION',
# 	cleanup_views= True	# ??? 
# )



# quantity = 'intensity'
# for view in views:

# 	fig = plot.subbox_mosaic(
# 		pipeline_output= cfg.dir.pipeline_output + "polaris/",
# 		quantity= quantity,
# 		view=view,
# 		wavelength_idx=0,      # first wavelength
# 		log=True,
# 		cmap="inferno",
# 		figsize=(6, 6),
# 		fontsize=9,
# 		sink_folders= [f'sink_{id :04d}'] #[f"sink_{id+1 :04d}" for id in sinks_IDs]
# 	)

# 	fig.savefig( cfg.dir.pipeline_output + f'{id}_{view}_{quantity}_ISO' + '.pdf', dpi=300, bbox_inches='tight')


# fig = plot.subbox_mosaic(
# 	cfg.dir.pipeline_output + "polaris/",
# 	quantity= "intensity",
# 	view="xy",
# 	wavelength_idx=0,      # first wavelength
# 	log=True,
# 	cmap="inferno",
#     fontsize=9,
# )

# fig.savefig( cfg.dir.pipeline_output + '57_I_xy' + '.pdf', dpi=200, bbox_inches='tight')


# # Optical depth 
# fig = plot.subbox_mosaic( cfg.dir.pipeline_output + "polaris/", quantity="tau", view="xy", log=False, wavelength_idx=0, cmap='turbo', fontsize=9, )

# fig.savefig( cfg.dir.pipeline_output + '50_tau_xy' + '.pdf', dpi=200, bbox_inches='tight')







# # Dust materials.    [either the refractive index tables (.nk files) or the cross-sections (*.dat files) in the POLARIS format]

# dustmix_ex = {		# sacha example
# 	0: { # mixture ID (1st mixture)
# 		0: { # component ID (1st component)
# 			'path': '/home/PERSONALE/gabriele.columba/POLARIS/input/dust_nk/silicate_d03.nk',
# 			'distribution': 'plaw', # power-law size distribution
# 			'fraction': .8, 	# 60% mass fraction of 1st mixture
# 			'density': 0, 		# using the default density defined in the dust model file
# 			'amin': 1.0e-08, 	# in m
# 			'amax': 1.0e-04, 	# in m
# 			'index': -3.5 		# MRN
# 		},
# 		1 :{ # component ID (2nd component)
# 			'path': '/home/PERSONALE/gabriele.columba/POLARIS/input/dust_nk/organics_p94.nk',
# 			'distribution': 'plaw', # MUST be the same for all components within a single mixture
# 			'fraction': 0.4, # 40% mass fraction of 1st mixture (the total should be 1)
# 			'density': 0,
# 			'amin': 5.0e-08,
# 			'amax': 5.0e-06,
# 			'index': -3.0
# 		}
# 	},
# 	1: { # mixture ID (only if the number of dust density distribution columns is greater than 1)
# 		0: { # component ID (a single component)
# 			'path': '/home/PERSONALE/gabriele.columba/POLARIS/input/dust_nk/silicate_d03.nk',
# 			'distribution': 'logn', # log-normal size distribution
# 			'fraction': 1.0, # 100% mass fraction of 2nd mixture
# 			'density': 3300, # kg/m^3
# 			'amin': 1.0e-08,
# 			'amax': 1.0e-06,
# 			'index': [1.0e-07, 0.5]
# 		}
# 	}
# }

# dustmix = {		# sacha example
# 	0: { # mixture ID (1st mixture)
# 		0: { # component ID (1st component)
# 			'path': '/home/PERSONALE/gabriele.columba/POLARIS/input/dust_nk/silicate_d03.nk',
# 			'distribution': 'plaw', # power-law size distribution
# 			'fraction': .8, 	# 60% mass fraction of 1st mixture
# 			'density': 0, 		# using the default density defined in the dust model file
# 			'amin': 1.0e-08, 	# in m
# 			'amax': 1.0e-04, 	# in m
# 			'index': -3.5 		# MRN
# 		},
# },}
