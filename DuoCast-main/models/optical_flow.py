import torch
import torch.nn as nn
import numpy as np
import cv2
from einops import rearrange

class OpticalFlowExtractor(nn.Module):
    """
    On-the-fly Optical Flow extraction module.
    Takes a tensor of shape [B, T_in, C, H, W] and computes dense optical flow
    between consecutive frames using OpenCV's Farneback algorithm.
    Returns the concatenated original sequence and the flow vectors.
    """
    def __init__(self, device='cpu'):
        super().__init__()
        self.device = device
        
    def _compute_flow_numpy(self, img1, img2):
        # Farneback requires single channel 8-bit or 32-bit floating point images
        flow = cv2.calcOpticalFlowFarneback(img1, img2, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        return flow # shape: (H, W, 2)
        
    def forward(self, x):
        """
        x: [B, T_in, C, H, W], values typically in [0, 1] or [-1, 1]
        Returns: [B, T_in * C + (T_in - 1) * 2, H, W] representing the flattened
                 original sequence concatenated with flow fields.
        """
        B, T_in, C, H, W = x.shape
        
        # We only compute flow if we have more than 1 frame
        if T_in < 2:
            # If no flow can be computed, pad with zeros
            flow_tensor = torch.zeros((B, T_in, 2, H, W), device=x.device, dtype=x.dtype)
            return torch.cat([x, flow_tensor], dim=2)
            
        # Convert to numpy for OpenCV processing
        x_np = x.detach().cpu().numpy()
        
        # If the input is batched, we need to compute flow for each batch and frame pair
        all_flows = []
        for b in range(B):
            batch_flows = []
            
            # The first frame has no previous frame, so its flow is zero
            batch_flows.append(torch.zeros((2, H, W)))
            
            for t in range(1, T_in):
                # Assuming grayscale (C=1) or using first channel if C>1
                frame1 = x_np[b, t-1, 0]
                frame2 = x_np[b, t, 0]
                
                # Convert to uint8 for robust Farneback (if inputs are [0,1] or [-1,1])
                f1_vis = np.clip((frame1 - frame1.min()) / (frame1.max() - frame1.min() + 1e-5) * 255.0, 0, 255).astype(np.uint8)
                f2_vis = np.clip((frame2 - frame2.min()) / (frame2.max() - frame2.min() + 1e-5) * 255.0, 0, 255).astype(np.uint8)
                
                flow = self._compute_flow_numpy(f1_vis, f2_vis)
                # Rearrange to (2, H, W)
                flow = rearrange(flow, 'h w c -> c h w')
                batch_flows.append(torch.from_numpy(flow))
            
            # Stack flows for this batch: [T_in, 2, H, W]
            batch_flows = torch.stack(batch_flows, dim=0)
            all_flows.append(batch_flows)
            
        # Stack over batches: [B, T_in, 2, H, W]
        flow_tensor = torch.stack(all_flows, dim=0).to(x.device).float()
        
        # Normalize flow roughly to [-1, 1] to keep model inputs stable
        flow_max = flow_tensor.abs().max() + 1e-5
        flow_tensor = flow_tensor / flow_max
        
        # Original features: [B, T_in, C, H, W]
        # Concatenate along channel dimension: [B, T_in, C + 2, H, W]
        out = torch.cat([x, flow_tensor], dim=2)
        
        return out
