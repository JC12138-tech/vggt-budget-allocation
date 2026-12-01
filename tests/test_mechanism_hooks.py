"""Tensor and pixel-coordinate checks for the isolated mechanism interventions."""
from pathlib import Path
import sys
import unittest
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from mechanism_hooks import resize_patches, resize_taps, sample_features, probe, GridHook


class HookTests(unittest.TestCase):
    def test_identity_preserves_object_and_special_tokens(self):
        x = torch.randn(2, 24*24, 7)
        self.assertIs(resize_patches(x,336), x)
        special = torch.randn(1, 2, 5, 7)
        taps = [None, torch.cat((special,x.reshape(1,2,576,7)),2)]
        result = resize_taps(taps,504,5)
        self.assertIsNone(result[0])
        self.assertTrue(torch.equal(result[1][:,:,:5],special))
        self.assertEqual(result[1].shape,(1,2,1301,7))

    def test_resize_preserves_constant_and_affine_interior(self):
        y,x = torch.meshgrid(torch.arange(24),torch.arange(24),indexing='ij')
        field = (2*x+3*y+1).float().reshape(1,576,1)
        actual = resize_patches(field,504).reshape(36,36)
        yp,xp = torch.meshgrid((torch.arange(36)+.5)*24/36-.5,
                               (torch.arange(36)+.5)*24/36-.5,indexing='ij')
        torch.testing.assert_close(actual[1:-1,1:-1],(2*xp+3*yp+1)[1:-1,1:-1])
        self.assertTrue(torch.equal(resize_patches(torch.ones(2,576,3),504),torch.ones(2,1296,3)))

    def test_native_centers_select_expected_patch_descriptors(self):
        # 28px canvas, two 14px patches per side; native coordinates use +0.5 convention.
        features = torch.eye(4)
        t = {'original_width':28,'original_height':28,'resized_width':28,'resized_height':28,
             'left':0,'top':0,'long_edge':28}
        uv = np.array([[7.,7.],[21.,7.],[7.,21.],[21.,21.]])
        torch.testing.assert_close(sample_features(features,uv,t),features)
        p = [{'source':0,'target':1,'uv_source':uv,'uv_target':uv,'diagonal':np.sqrt(2)*28}]
        rows = probe(torch.stack((features,features)),[t,t],p,{'probe_correct_diagonal_fraction':.01})
        self.assertEqual(rows[0]['correct_fraction'],1)

    def test_hook_changes_encoder_input_and_only_patch_output(self):
        class Encoder(torch.nn.Module):
            def forward(self,x):
                return {'x_norm_patchtokens':x.mean(1).reshape(len(x),-1,1), 'registers':'untouched'}
        class Aggregator(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.patch_embed=Encoder()
                self._resnet_mean=0
                self._resnet_std=1
        a=Aggregator()
        hook=GridHook(a)
        hook.setting={'encoder':28,'fusion':42}
        # Fake encoder emits a 2x2 patch grid from a 2x2 spatial input.
        hook.encoder_rgb=torch.ones(1,1,3,28,28)
        # Test output hook independently of fake encoder patchification.
        original={'x_norm_patchtokens':torch.ones(1,4,3),'registers':'untouched'}
        result=hook.after(None,None,original)
        self.assertEqual(result['x_norm_patchtokens'].shape,(1,9,3))
        self.assertEqual(result['registers'],'untouched')
        self.assertEqual(hook.before(None,(torch.zeros(1,3,42,42),))[0].shape,(1,3,28,28))
        hook.close()


if __name__=='__main__':
    unittest.main()
