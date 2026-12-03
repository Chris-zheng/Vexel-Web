import type { UnifiedRecipe } from '../types/vexel';
import { UNRECOGNIZED_MANUAL_RECIPE_ID } from './operators';

export type RecipeCategoryId =
  | 'saved'
  | 'particles'
  | 'materials'
  | 'semiconductor'
  | 'bio_fluid'
  | 'general';

export type RecipeIconKey =
  | 'saved'
  | 'particles'
  | 'stacked'
  | 'layers'
  | 'curved_layers'
  | 'fibres'
  | 'lines'
  | 'holes'
  | 'pcb'
  | 'cells'
  | 'nested_cells'
  | 'droplet'
  | 'fluorescence'
  | 'threshold'
  | 'manual';

export interface RecipeCategorySpec {
  id: RecipeCategoryId;
  labelZh: string;
  labelEn: string;
  shortLabelZh: string;
  shortLabelEn: string;
}

export interface RecipeCatalogEntry {
  recipeId: string;
  category: Exclude<RecipeCategoryId, 'saved'>;
  icon: RecipeIconKey;
  shortNameZh: string;
  shortNameEn: string;
  scopeZh: string;
  scopeEn: string;
}

export const RECIPE_CATEGORIES: RecipeCategorySpec[] = [
  {
    id: 'saved',
    labelZh: '我的配方',
    labelEn: 'Saved Recipes',
    shortLabelZh: '我的',
    shortLabelEn: 'Saved',
  },
  {
    id: 'particles',
    labelZh: '颗粒与微粒',
    labelEn: 'Particles & Powders',
    shortLabelZh: '颗粒',
    shortLabelEn: 'Particles',
  },
  {
    id: 'materials',
    labelZh: '多层与纤维',
    labelEn: 'Layers & Fibres',
    shortLabelZh: '材料',
    shortLabelEn: 'Layers',
  },
  {
    id: 'semiconductor',
    labelZh: '半导体与电路',
    labelEn: 'Semiconductor & PCB',
    shortLabelZh: '芯片/PCB',
    shortLabelEn: 'Semi',
  },
  {
    id: 'bio_fluid',
    labelZh: '细胞与液滴',
    labelEn: 'Cells & Droplets',
    shortLabelZh: '生物/液滴',
    shortLabelEn: 'Bio',
  },
  {
    id: 'general',
    labelZh: '通用与手工',
    labelEn: 'General & Manual',
    shortLabelZh: '通用',
    shortLabelEn: 'General',
  },
];

export const RECIPE_CATALOG_MAP: Record<string, RecipeCatalogEntry> = {
  sem_particles: {
    recipeId: 'sem_particles',
    category: 'particles',
    icon: 'particles',
    shortNameZh: '常规颗粒分割',
    shortNameEn: 'Standard Particles',
    scopeZh: '粒径 d10/d50/d90 与形貌分类',
    scopeEn: 'Size d10/d50/d90 & morphology classes',
  },
  sem_stacked_particles: {
    recipeId: 'sem_stacked_particles',
    category: 'particles',
    icon: 'stacked',
    shortNameZh: '亮边叠加颗粒',
    shortNameEn: 'Stacked Bright-Edge',
    scopeZh: '二次电子亮边分水岭与遮挡拆分',
    scopeEn: 'Bright-rim barrier watershed & occlusion',
  },
  encapsulin_nanocages: {
    recipeId: 'encapsulin_nanocages',
    category: 'particles',
    icon: 'particles',
    shortNameZh: '封装蛋白 Encapsulin',
    shortNameEn: 'Encapsulin Nanocages',
    scopeZh: '外暗影+亮膜+内深色颗粒同心环壳识别',
    scopeEn: 'Concentric dark-shadow + bright-shell + cargo rings',
  },
  sem_multilayer: {
    recipeId: 'sem_multilayer',
    category: 'materials',
    icon: 'layers',
    shortNameZh: '平直多层膜厚',
    shortNameEn: 'Flat Multilayer Stack',
    scopeZh: '截面层数统计与逐层厚度',
    scopeEn: 'Tilt-corrected layer count & thickness',
  },
  sem_curved_multilayer: {
    recipeId: 'sem_curved_multilayer',
    category: 'materials',
    icon: 'curved_layers',
    shortNameZh: '弯曲 / 弱对比多层',
    shortNameEn: 'Curved / Low-Contrast Layers',
    scopeZh: '各向异性增强与弯曲层追踪',
    scopeEn: 'Coherence filter & curved iso-layer tracking',
  },
  sem_fibres: {
    recipeId: 'sem_fibres',
    category: 'materials',
    icon: 'fibres',
    shortNameZh: '纤维直径与取向',
    shortNameEn: 'Fibres & Alignment',
    scopeZh: '中心线法向直径与取向角分布',
    scopeEn: 'Centre-line diameter & orientation angle',
  },
  sem_lines: {
    recipeId: 'sem_lines',
    category: 'semiconductor',
    icon: 'lines',
    shortNameZh: '线条 CD / LER',
    shortNameEn: 'Line/Space CD & LER',
    scopeZh: '亚像素线宽与 3σ 粗糙度',
    scopeEn: 'Sub-pixel CD, pitch & unbiased 3σ LER/LWR',
  },
  sem_holes: {
    recipeId: 'sem_holes',
    category: 'semiconductor',
    icon: 'holes',
    shortNameZh: '接触孔阵列',
    shortNameEn: 'Contact Hole Array',
    scopeZh: '孔径均匀性与缺孔自动定位',
    scopeEn: 'Via uniformity, pitch & missing-hole check',
  },
  pcb_inspection: {
    recipeId: 'pcb_inspection',
    category: 'semiconductor',
    icon: 'pcb',
    shortNameZh: 'PCB 走线与焊盘',
    shortNameEn: 'PCB Traces & Pads',
    scopeZh: '铜线宽、焊盘统计与覆铜率',
    scopeEn: 'Copper trace width, pads & coverage',
  },
  cell_segmentation: {
    recipeId: 'cell_segmentation',
    category: 'bio_fluid',
    icon: 'cells',
    shortNameZh: '细胞计数与融合度',
    shortNameEn: 'Cell Count & Confluency',
    scopeZh: '明场 / 荧光细胞自动分割',
    scopeEn: 'Brightfield / fluorescence cell count & area',
  },
  nested_cell_nucleus: {
    recipeId: 'nested_cell_nucleus',
    category: 'bio_fluid',
    icon: 'nested_cells',
    shortNameZh: '细胞 → 核嵌套占比',
    shortNameEn: 'Cell → Nested Nucleus',
    scopeZh: '细胞外膜与内部核质面积比',
    scopeEn: 'Parent boundary & constrained N/C ratio',
  },
  droplet_encapsulation: {
    recipeId: 'droplet_encapsulation',
    category: 'bio_fluid',
    icon: 'droplet',
    shortNameZh: '微液滴与细胞包裹',
    shortNameEn: 'Droplet Size & Cells',
    scopeZh: '粒径 CV、体积与泊松分布拟合',
    scopeEn: 'Droplet CV, volume & Poisson cell fit',
  },
  droplet_fluorescence: {
    recipeId: 'droplet_fluorescence',
    category: 'bio_fluid',
    icon: 'fluorescence',
    shortNameZh: '液滴荧光 ddPCR',
    shortNameEn: 'Droplet ddPCR',
    scopeZh: '荧光通道自动阴阳判读与拷贝数',
    scopeEn: 'Positive/negative calls & copies/droplet',
  },
  generic_intensity_seg: {
    recipeId: 'generic_intensity_seg',
    category: 'general',
    icon: 'threshold',
    shortNameZh: '通用灰度阈值',
    shortNameEn: 'Generic Intensity Threshold',
    scopeZh: 'Otsu / 自适应通用连通域分割',
    scopeEn: 'Otsu / adaptive general-purpose regions',
  },
  [UNRECOGNIZED_MANUAL_RECIPE_ID]: {
    recipeId: UNRECOGNIZED_MANUAL_RECIPE_ID,
    category: 'general',
    icon: 'manual',
    shortNameZh: '纯手工标注 / 测量',
    shortNameEn: 'Manual Annotate / Measure',
    scopeZh: '不启用自动分割，仅用手动工具',
    scopeEn: 'No auto segmentation — manual tools only',
  },
};

export function getRecipeDisplayMeta(
  recipe: Pick<UnifiedRecipe, 'id' | 'name' | 'nameZh' | 'nameEn' | 'isCustom' | 'descriptionZh' | 'descriptionEn'>,
  lang: 'zh' | 'en'
): {
  title: string;
  scope: string;
  category: RecipeCategoryId;
  categoryLabel: string;
  icon: RecipeIconKey;
} {
  if (recipe.isCustom) {
    const savedCat = RECIPE_CATEGORIES[0];
    return {
      title: recipe.name || (lang === 'zh' ? recipe.nameZh : recipe.nameEn),
      scope:
        lang === 'zh'
          ? '用户自定义 / AI 精修配方'
          : 'Custom / AI-refined saved recipe',
      category: 'saved',
      categoryLabel: lang === 'zh' ? savedCat.labelZh : savedCat.labelEn,
      icon: 'saved',
    };
  }
  const meta = RECIPE_CATALOG_MAP[recipe.id];
  if (meta) {
    const cat = RECIPE_CATEGORIES.find((c) => c.id === meta.category) ?? RECIPE_CATEGORIES[RECIPE_CATEGORIES.length - 1];
    return {
      title: lang === 'zh' ? meta.shortNameZh : meta.shortNameEn,
      scope: lang === 'zh' ? meta.scopeZh : meta.scopeEn,
      category: meta.category,
      categoryLabel: lang === 'zh' ? cat.labelZh : cat.labelEn,
      icon: meta.icon,
    };
  }
  const fallbackCat = RECIPE_CATEGORIES[RECIPE_CATEGORIES.length - 1];
  return {
    title: lang === 'zh' ? recipe.nameZh : recipe.nameEn,
    scope: lang === 'zh' ? recipe.descriptionZh : recipe.descriptionEn,
    category: 'general',
    categoryLabel: lang === 'zh' ? fallbackCat.labelZh : fallbackCat.labelEn,
    icon: 'threshold',
  };
}
