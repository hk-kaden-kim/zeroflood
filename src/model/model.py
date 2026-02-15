
# Model definition

class TerraMindModel():
    def __init__(self, size, modality, tim=[], num_classes=2):

        model_args = {
            "backbone_modalities": modality,
            "backbone_pretrained": True,
        }

        if 'S2L2A_6' in modality:
            model_args['backbone_bands'] = {
                "S2L2A_6": [
                    "BLUE", "GREEN", "RED",     # index: 1, 2, 3
                    "NIR_NARROW",               # index: 8
                    "SWIR_1", "SWIR_2"],        # index: 10, 11
            }
        
        if size in ['base', 'large']:
            backbone = f"terramind_v1_{size}"
            necks = [
                {"name": "ReshapeTokensToImage", "remove_cls_token": False},
                {"name": "SelectIndices", "indices": [2, 5, 8, 11] if size == 'base' else [5, 11, 17, 23]},
                {"name": "LearnedInterpolateToPyramidal"}
                ]
        else:
            assert False, f"{size} is not supported... choose one of 'base' 'large' "
        
        if len(tim) != 0:
            backbone += "_tim"
            model_args['backbone_tim_modalities'] = tim

        model_args['backbone'] = backbone
        model_args['necks'] = necks

        model_args['num_classes'] = num_classes
        # model_args['decoder'] = 'UNetDecoder'
        # model_args['decoder_channels'] = [512, 256, 128, 64]           
        model_args['decoder'] = 'UperNetDecoder'
        model_args['decoder_channels'] = 256  
        

        self.model_args = model_args

    def get_args(self):
        return self.model_args


class PrithviModel():
    def __init__(self, size, num_classes=2):

        model_args = {
            "backbone_pretrained": True,
            "backbone_bands": [
                "BLUE", "GREEN", "RED",     # index: 1, 2, 3
                "NIR_NARROW",               # index: 8
                "SWIR_1", "SWIR_2"],        # index: 10, 11
        }

        if size in ['300', '600']:
            backbone = f"prithvi_eo_v2_{size}"
            necks = [
                {"name": "ReshapeTokensToImage"},
                {"name": "SelectIndices", "indices": [5, 11, 17, 23] if size == '300' else [7, 15, 23, 31]},
                {"name": "LearnedInterpolateToPyramidal"}
                ]
        else:
            assert False, f"{size} is not supported... choose one of 'base' 'large' "
        
        model_args['backbone'] = backbone
        model_args['necks'] = necks

        model_args['num_classes'] = num_classes
        # model_args['decoder'] = 'UNetDecoder'
        # model_args['decoder_channels'] = [512, 256, 128, 64]
        model_args['decoder'] = 'UperNetDecoder'
        model_args['decoder_channels'] = 256  
        
        self.model_args = model_args

    def get_args(self):
        return self.model_args
