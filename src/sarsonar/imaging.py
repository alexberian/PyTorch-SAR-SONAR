'''
Image formation from range signals: convolutional back projection for spotlight SAR, and strip map
back projection.
'''
import warnings

import numpy as np
import torch

from .geometry import dot_product


SIGNAL_INTERPOLATIONS = ('bilinear', 'sinc')


def interpolate_samples(samples, sample_pos, query_pos, method = 'bilinear', interpolation_fs = None,
                        batch_size = None):
    '''
    Interpolate each pulse's samples at arbitrary positions along that pulse.

    'sinc' is the band-limited reconstruction sum_d samples_d * sinc(fs*(q - pos_d)), which builds an
    (N,P,T,D) tensor and so is the expensive one. 'bilinear' blends the two samples on either side
    of each query -- along a 1D signal that is plain linear interpolation -- and only needs
    (N,P,T). It assumes sample_pos is uniformly spaced along the last dim, which every caller's
    range samples are (interpolate_signal lays them out with linspace). Queries outside the sampled
    span read 0, which is what the sinc sum tends to far off the ends.

    inputs:
        samples: (N,P,D) - the signal samples, real or complex
        sample_pos: (N,P,D) - the position of each sample, uniformly spaced along D
        query_pos: (N,P,T) - where to read the signal
        method: str - 'bilinear' or 'sinc'
        interpolation_fs: float or tensor broadcastable to (N,P,1,1) - the sample rate; sinc only
        batch_size: int or None - queries per pass, bounding sinc's (N,P,T,D) tensor; None does all
            T at once. bilinear ignores it
    outputs:
        interpolated: (N,P,T) - the signal at query_pos
    '''
    N,P,D = samples.shape
    T = query_pos.shape[-1]

    if method == 'bilinear':
        # fractional sample index of each query
        start = sample_pos[..., :1]  # (N,P,1)
        step = (sample_pos[..., -1:] - start) / (D - 1)  # (N,P,1)
        idx = (query_pos - start) / step  # (N,P,T)
        in_span = (idx >= 0) & (idx <= D - 1)  # (N,P,T)

        # clamp the left neighbor to D-2 so the last sample is reached with frac = 1
        i0 = torch.floor(idx).clamp(0, D - 2)  # (N,P,T)
        frac = (idx - i0).to(samples.real.dtype)  # (N,P,T)
        i0 = i0.long()
        v0 = torch.gather(samples, -1, i0)  # (N,P,T)
        v1 = torch.gather(samples, -1, i0 + 1)  # (N,P,T)
        return (v0 * (1 - frac) + v1 * frac) * in_span  # (N,P,T)

    if method != 'sinc':
        raise ValueError('Invalid signal interpolation \'%s\', expected one of %s'
                         % (method, SIGNAL_INTERPOLATIONS))

    if batch_size is None:
        batch_size = T
    interpolated = torch.zeros(N, P, T, dtype=samples.dtype, device=samples.device)
    for t_start in range(0, T, batch_size):
        t_end = min(t_start + batch_size, T)
        bT = t_end - t_start
        query_batch = query_pos[:, :, t_start:t_end]  # (N,P,bT)
        interpolated[:, :, t_start:t_end] = torch.sum(
            samples.reshape(N,P,1,D) *
            torch.sinc( interpolation_fs * (query_batch.reshape(N,P,bT,1) - sample_pos.reshape(N,P,1,D)) ), # (N,P,bT,D)
            dim=-1
        ) # (N,P,bT)
    return interpolated


def projected_CBP(
    signal,
    sample_z,
    trajectory,
    spatial_fs,
    image_plane_rotation_deg = 0,
    image_width = 64,
    image_height = 64,
    image_plane_width = 1,
    image_plane_height = 1,
    batch_size = None,
    coherent_integration = True,
    wavelength = None,
    signal_interpolation = 'bilinear',
):
    '''
    does some projection then runs the 2D convolutional back projection algorithm
    
    inputs:
        signal: (T,P,Z) - the signal to be back projected
        sample_z: (T,P,Z,) - the range samples
        trajectory: (T,P,3) - the location of the sensor for each pulse
        image_plane_rotation_deg: (T,) - the rotation angle of the image plane in degrees.
        spatial_fs: float - the spatial frequency sampling rate
        coherent_integration: bool - removes the round trip carrier phase at every pixel's range, so
            the pulses sum in phase. requires that the signal be complex values and wavelength is provided.
        wavelength: float or None - wavelength for coherent integration.
        signal_interpolation: str - 'bilinear' or 'sinc', how each pulse is read at a pixel's range
    outputs:
        image: (T,H,W) - the computed image
    '''
    # gather shape constants
    T,P,Z = signal.shape

    coherent = False
    if coherent_integration:
        if wavelength is None:
            warnings.warn(
                'coherent_integration is True but wavelength is None; '
                'skipping phase correction.'
            )
        elif not torch.is_complex(signal):
            warnings.warn(
                'coherent_integration is True but signal is not complex; '
                'skipping phase correction.'
            )
        else:
            coherent = True

    # calculate sqrt(w_1*2 + w_2*2) because i use it alot in this function
    forward_vector = -trajectory/torch.norm(trajectory,dim=-1,keepdim=True) # (T,P,3)
    ground_vec_mag = torch.sqrt(torch.sum(forward_vector[:,:,:2]**2,dim=-1,keepdim=True)) # (T,P,1)

    # calculate projected r from sample_z
    sample_r = sample_z - torch.linalg.vector_norm(trajectory,dim=-1,keepdim=True) # (T,P,Z)
    projected_r = sample_r / ground_vec_mag # (T,P,Z)

    # calculate the forward vector on the x-y plane
    line_vector = forward_vector[...,:2] / ground_vec_mag # (T,P,2)

    # convert to ground plane fs
    projected_fs = spatial_fs * ground_vec_mag.reshape(T,P) # (T,P,1)

    # split the carrier exp(4j pi z / wavelength) into its phase at the origin's range, removed here,
    # and a frequency along projected_r, which CBP_2D removes at each pixel
    carrier = None
    if coherent:
        origin_range = torch.linalg.vector_norm(trajectory,dim=-1,keepdim=True) # (T,P,1)
        signal = signal * torch.exp( -4j * np.pi * origin_range / wavelength )
        carrier = 2 / wavelength * ground_vec_mag.reshape(T,P) # (T,P)

    # run the 2D CBP
    sar_image = CBP_2D(
        signal,
        projected_r,
        line_vector,
        projected_fs,
        image_plane_rotation_deg = image_plane_rotation_deg,
        image_width              = image_width,
        image_height             = image_height,
        image_plane_width        = image_plane_width,
        image_plane_height       = image_plane_height,
        batch_size               = batch_size,
        signal_interpolation     = signal_interpolation,
        carrier                  = carrier,
    ) # (T,H,W)
    
    return sar_image


def CBP_2D( pf,
            r,
            line_vector,
            interpolation_fs,
            image_plane_rotation_deg = 0,
            image_width = 64,
            image_height = 64,
            image_plane_width = 1,
            image_plane_height = 1,
            batch_size = None,
            signal_interpolation = 'bilinear',
            carrier = None,
    ):
    '''
    Convolutional back projection algorithm in 2D

    inputs:
        pf: (N,P,R) - the projection functions
        r: (N,P,R) - the radial distance of each sample in the projection functions
        line_vector: (N,P,2) - the vector of the origin crossing line that each projection function corresponds to
        interpolation_fs: (N,P) - the spatial frequency sampling rate of the projection functions
        image_plane_rotation_def: (N,) - the rotation angle of the image plane in degrees. 0 degrees means the top left of the image plane is aligned with the +y and -x axes
        batch_size: int or None - pixels interpolated per pass under sinc interpolation
        signal_interpolation: str - 'bilinear' or 'sinc', see interpolate_samples
        carrier: (N,P) or None - carrier frequency of each projection function in cycles per unit r.
            It is removed after the interpolation: shifting the samples instead would need
            interpolation_fs > bandwidth + 2*carrier to keep them from aliasing

    outputs:
        image: (N,H,W) - the computed image

    Dimensions:
        N: number of images
        P: number of projection functions
        R: number of radial samples per projection function
        H: image height
        W: image width
        T: number of target image pixels (H*W)
    '''
    # Get shapes
    N,P,R = pf.shape
    H = image_height
    W = image_width
    T = H * W
    device = pf.device

    # filter with |r| in frequency domain (equation 2.30)
    pf_freq = torch.fft.fftshift(torch.fft.fft(pf, dim=-1), dim=-1)  # (N,P,R)
    ramp = r.reshape(N,P,R)  # linear in the bin index, so it stands in for frequency
    if carrier is not None:
        # the same ramp, centered on the carrier; one unit of frequency is R / fs^2 units of r
        ramp = ramp - (carrier * R / interpolation_fs**2).reshape(N,P,1)
    filtered_pf_freq = pf_freq * torch.abs(ramp) # (N,P,R)
    filtered_pf = torch.fft.ifft(torch.fft.ifftshift(filtered_pf_freq, dim=-1), dim=-1)  # (N,P,R)

    # create grid of target image cooordinates on the ground plane
    x_coord,y_coord = torch.meshgrid(   torch.linspace(-image_plane_width/2, image_plane_width/2, image_width, device=device, dtype=r.dtype),
                                        torch.linspace(image_plane_height/2 , -image_plane_height/2 , image_height , device=device, dtype=r.dtype),
                                        indexing='xy')  # (H,W)
    coord_grid = torch.stack((x_coord, y_coord), dim=-1).float() # (H,W,2)

    # rotate the image plane according to the desired rotation angle
    rotation_rad = image_plane_rotation_deg * (np.pi / 180.0)  # convert to radians
    rotation_matrix = torch.stack([
        torch.cos(rotation_rad), -torch.sin(rotation_rad), torch.sin(rotation_rad), torch.cos(rotation_rad)
    ], dim=-1) # (N,4)
    coord_grid = rotation_matrix.reshape(N,1,2,2) @ coord_grid.reshape(1,T,2,1)  # (N,T,2,1)

    # interpolate pixel coordinated projected onto the filtered signal
    line_vector = torch.nn.functional.normalize(line_vector, dim=-1) # (N,P,2)
    r_coord = torch.sum(line_vector[...,:2].reshape(N,P,1,2) * coord_grid.reshape(N,1,T,2), dim=-1)  # (N,P,T)

    interpolated_r_points = interpolate_samples(
        filtered_pf,
        r,
        r_coord,
        method = signal_interpolation,
        interpolation_fs = interpolation_fs.reshape(N,P,1,1),
        batch_size = batch_size,
    ) # (N,P,T)

    if carrier is not None:
        interpolated_r_points = interpolated_r_points * torch.exp( -2j * np.pi * carrier.reshape(N,P,1) * r_coord ) # (N,P,T)
    
    # integrate over theta (eqation 2.31)
    image = torch.sum(interpolated_r_points, dim=1) / (4*np.pi**2)  # (N,T)

    # reshape and convert to real-valued images
    image = image.reshape(N,image_height,image_width) # (N,H,W)
    return torch.sqrt(image.real**2 + image.imag**2)  # (N,H,W)


def strip_map_imaging(  signal,
                        wavelength,
                        trajectory,
                        sample_dist,
                        interpolation_fs,
                        planar_wave = True,
                        attenuation_coeff = 0,
                        image_plane_rotation_deg = 0,
                        image_width = 64,
                        image_height = 64,
                        image_plane_width = 1,
                        image_plane_height = 1,
                        batch_size = None,
                        signal_interpolation = 'bilinear',
    ):
    '''
    Strip map imaging algorithm, we only render the ground 
    plane and assume the image plane is about the origin.

    reflectivity at point x is given by
    avg_over_pulses{ filtered_signal(pulse, distance_to_x) * exp(attenuation_coeff * 2 * distance_to_x) }
    where filtered_signal is the pulse's samples demodulated by exp(-j*4*pi/wavelength*sample_dist)
    and then multiplied by |k| in the frequency domain -- the same ramp CBP_2D applies. We interpolate
    that at distance_to_x for each pulse's signal. Backprojecting unfiltered gives the laminogram
    instead, which divides the image spectrum by |k| and washes the scene out.

    inputs:
        signal: (N,P,D) - the signal to be back projected
        wavelength: - the wavelength
        attenuation_coeff: - the attenuation coefficient of the medium
        trajectory: (N,P,3) - the trajectory of the sensor
        sample_dist: (N,P,D) - the distance samples
        interpolation_fs: float - the spatial frequency sampling rate
        image_plane_rotation_def: (N,) - the rotation angle of the image plane in degrees. 0 degrees means the top left of the image plane is aligned with the +y and -x axes
        batch_size: int or None - pixels interpolated per pass, bounding the (N,P,T,D) sinc tensor; None does all T at once
        signal_interpolation: str - 'bilinear' or 'sinc', see interpolate_samples

    outputs:
        image: (N,H,W) - the computed image

    Dimensions:
        N: number of images
        P: number of pulses
        D: number of distance samples per pulse
        H: image height
        W: image width
        T: number of target image pixels (H*W)
    '''
    # get shapes
    N,P,D = signal.shape
    H = image_height
    W = image_width
    T = H * W
    device = signal.device

    # create grid of target image cooordinates on the ground plane
    dtype = sample_dist.dtype
    x_coord,y_coord = torch.meshgrid(   torch.linspace(-image_plane_width/2, image_plane_width/2, image_width, device=device, dtype=dtype),
                                        torch.linspace(image_plane_height/2 , -image_plane_height/2 , image_height , device=device, dtype=dtype),
                                        indexing='xy')  # (H,W)
    coord_grid = torch.stack((x_coord, y_coord), dim=-1).float() # (H,W,2)

    # rotate the image plane according to the desired rotation angle
    rotation_rad = image_plane_rotation_deg * (np.pi / 180.0)  # convert to radians
    rotation_matrix = torch.stack([
        torch.cos(rotation_rad), -torch.sin(rotation_rad), torch.sin(rotation_rad), torch.cos(rotation_rad)
    ], dim=-1) # (N,4)
    coord_grid = rotation_matrix.reshape(N,1,2,2) @ coord_grid.reshape(1,T,2,1)  # (N,T,2,1)

    # compute distance from each pulse to each pixel
    coord_grid = torch.cat([coord_grid.reshape(N,T,2), torch.zeros((N,T,1), device=device, dtype=coord_grid.dtype)], dim=-1)  # (N,T,3)
    if planar_wave:
        mag_trajectory = torch.norm(trajectory, dim=-1, keepdim=True)  # (N,P,1)
        forward_vector = -trajectory / mag_trajectory  # (N,P,3)
        distance_to_pixel = mag_trajectory + dot_product( coord_grid.reshape(N,1,T,3), forward_vector.reshape(N,P,1,3) )  # (N,P,T)
    else:
        distance_to_pixel = torch.norm( trajectory.reshape(N,P,1,3) - coord_grid.reshape(N,1,T,3), dim=-1 )  # (N,P,T)

    # demodulate the carrier off the samples, so the ramp below nulls at the k-space origin
    signal = signal * torch.exp( -1j * 4 * np.pi * sample_dist / wavelength )  # (N,P,D)

    # filter with |k| as CBP_2D does; sample_dist is linear in index so it stands in for frequency
    radial_k = sample_dist - torch.norm(trajectory, dim=-1, keepdim=True)  # (N,P,D)
    signal_freq = torch.fft.fftshift(torch.fft.fft(signal, dim=-1), dim=-1)  # (N,P,D)
    signal = torch.fft.ifft(torch.fft.ifftshift(signal_freq * torch.abs(radial_k), dim=-1), dim=-1)  # (N,P,D)

    # interpolate signal at distance_to_pixel
    signal_at_distance_to_pixel = interpolate_samples(
        signal,
        sample_dist,
        distance_to_pixel,
        method = signal_interpolation,
        interpolation_fs = interpolation_fs,
        batch_size = batch_size,
    ) # (N,P,T)
    
    # compute estimate of reflectivity; the carrier came off the samples above
    reflectivity_estimate = torch.mean( signal_at_distance_to_pixel * \
                                        # distance_to_pixel**2 * \
                                        torch.exp( 2*attenuation_coeff * distance_to_pixel )
                                    , dim=1)  # (N,T)

    # reshape and convert to real-valued images
    image = reflectivity_estimate.reshape(N,image_height,image_width) # (N,H,W)
    return torch.sqrt(image.real**2 + image.imag**2)  # (N,H,W)
