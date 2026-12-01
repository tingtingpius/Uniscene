"""Frozen unified metrics with the aligned checkpoint's SegRGB readout."""
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import evaluate_unified_models as evaluation
from uni3r.joint_alignment import CONTRACT, GEOMETRY_CONTRACT, SemanticAuxiliary, predict_joint
from uni3r.lseg import LSegFeatureExtractor

SOURCE_GEOMETRY_CONTRACT = None

class AlignedVisionBanana(evaluation.VisionBanana):
    joint_alignment_readout = True

    def __init__(self, args, device, rank, world):
        global SOURCE_GEOMETRY_CONTRACT
        main = torch.load(args.checkpoint, map_location='cpu')
        if main.get('conditioning_contract') != CONTRACT:
            raise ValueError('Use the legacy evaluator for legacy weights')
        super().__init__(args, device, rank, world)
        SOURCE_GEOMETRY_CONTRACT=main.get('geometry_contract','legacy_observation_warp_v0')
        if SOURCE_GEOMETRY_CONTRACT not in {GEOMETRY_CONTRACT,'legacy_observation_warp_v0'}:
            raise ValueError(f'Unknown source geometry contract: {SOURCE_GEOMETRY_CONTRACT}')
        self.flow.geometry_source_contract=SOURCE_GEOMETRY_CONTRACT
        spec = json.loads((Path(args.wan_checkpoint)/'config.json').read_text())
        self.flow.alignment_aux = SemanticAuxiliary(spec['dim'], spec['num_layers']//2-1,
                                                    not main['config']['disable_lseg_condition']).to(device)
        self.flow.alignment_aux.load_state_dict(main['alignment_aux'], strict=True)
        self.flow.alignment_aux.requires_grad_(False).eval()
        self.flow.semantic_slots_unknown = True
        self.lseg = LSegFeatureExtractor.from_pretrained(args.lseg_checkpoint, half_res=True)
        self.lseg.requires_grad_(False).eval().to(device=device, dtype=torch.bfloat16)

    @torch.no_grad()
    def predict(self, observed, intr, poses):
        rgb, depth, labels, _ = predict_joint(self.flow, self.backbone, self.geometry,
                                             self.lseg, observed, intr, poses,
                                             [self.prompt]*observed.shape[0],
                                             steps=evaluation.SPEC['inference_steps'],
                                             seed=evaluation.SPEC['generation_seed'])
        registration=self.flow.geometry_registration
        print('GEOMETRY_REGISTRATION',json.dumps(dict(scale=registration['scale'].tolist(),
              valid=registration['valid'].tolist(),method=registration['method'],matches=registration['matches'])),flush=True)
        return rgb, depth, labels


if __name__ == '__main__':
    evaluation.VisionBanana = AlignedVisionBanana
    atomic_json = evaluation.atomic_json
    def save_result(path, payload):
        if payload.get('backend') == 'visionbanana':
            payload['semantic_readout'] = 'generated_RGB_nearest_palette21'
            payload['conditioning_contract'] = CONTRACT
            payload['geometry_contract'] = GEOMETRY_CONTRACT
            payload['geometry_conditioning_contract'] = SOURCE_GEOMETRY_CONTRACT
            payload['geometry_readout'] = 'observed-only metric registration; canonical XYZ on supplied camera rays'
        return atomic_json(path, payload)
    evaluation.atomic_json = save_result
    # Evaluation progress identifies this readout entry independently of the legacy one.
    evaluation.__file__ = __file__
    original_hash=evaluation.file_hash
    def readout_hash(path):
        if Path(path).resolve()==Path(__file__).resolve():
            import hashlib
            root=Path(__file__).resolve().parents[1]
            files=[Path(__file__),root/'uni3r/joint_alignment.py',root/'uni3r/geometry_registration.py',
                   root/'uni3r/geometry_warp.py',root/'uni3r/wan_diffusion.py',root/'scripts/evaluate_unified_models.py']
            return hashlib.sha256(b''.join(p.read_bytes() for p in files)).hexdigest()
        return original_hash(path)
    evaluation.file_hash=readout_hash
    evaluation.main()
