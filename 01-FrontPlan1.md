# 前端改进实施计划 - 开发路线图

**项目**: gastric-scan-next
**当前完成度**: 65%
**目标**: 提升至 90%+ 完成度
**制定日期**: 2026-01-25

---

## 📋 执行原则

1. **渐进式改进** - 每个阶段独立可验证，不影响现有功能
2. **科研优先** - 优先保障已有的科研功能稳定性
3. **性能为重** - 优先解决性能瓶颈问题
4. **快速见效** - 优先实施投入产出比高的功能

---

## 🚀 短期计划（1-2周）- 速赢任务

> **目标**: 解决关键性能问题，完善核心体验
> **预计工时**: 20-30 小时
> **优先级**: 🔴 高

### Week 1: 性能优化核心

#### 任务 1.1: 启用虚拟滚动 ⏱️ 2-3小时
**文件**: [components/PatientList.tsx](components/PatientList.tsx)

**现状**: `react-window` 已安装但未使用，当前用分页替代

**实施步骤**:
```typescript
// 1. 导入 FixedSizeList
import { FixedSizeList } from 'react-window';

// 2. 替换现有的 map 渲染
<FixedSizeList
  height={800}  // 可视区域高度
  itemCount={filteredGroups.length}
  itemSize={80}  // 每个患者卡片高度
  width="100%"
>
  {({ index, style }) => {
    const group = filteredGroups[index];
    return (
      <div style={style}>
        <PatientListItem group={group} {...props} />
      </div>
    );
  }}
</FixedSizeList>

// 3. 保留现有的过滤和排序逻辑
```

**验证**:
- 加载 500+ 患者时滚动帧率保持 60fps
- 内存占用不超过 200MB
- 过滤功能正常工作

---

#### 任务 1.2: TypeScript 类型严格化 ⏱️ 1-2小时
**文件**: [lib/types.ts](lib/types.ts)

**现状**: TStage/NStage 使用 `string`，缺乏类型安全

**实施步骤**:
```typescript
// 1. 在 types.ts 中定义严格类型
export type TStage = 'T1' | 'T2' | 'T3' | 'T4a' | 'T4b';
export type NStage = 'N0' | 'N1' | 'N2' | 'N3a' | 'N3b';
export type MStage = 'M0' | 'M1';
export type RiskLevel = 'low' | 'medium' | 'high';

// 2. 更新 DiagnosisResult 接口
export interface DiagnosisResult {
  tStage: TStage;  // 从 string 改为 TStage
  nStage: NStage;  // 从 string 改为 NStage
  mStage?: MStage;
  riskLevel: RiskLevel;
  confidence: {
    overall: number;
    tStage: number;
    nStage: number;
  };
  reasoning: string;
}

// 3. 全局搜索替换所有返回诊断结果的函数
// 确保返回值符合新的字面值类型
```

**验证**:
- `npm run build` 无类型错误
- 诊断逻辑中错误的分期赋值会被 TypeScript 捕获

---

#### 任务 1.3: 代码分割 - 动态导入重型组件 ⏱️ 2小时
**文件**: [app/page.tsx](app/page.tsx), [components/DiagnosisPanel.tsx](components/DiagnosisPanel.tsx)

**现状**: 所有组件同步导入，首屏包体积大

**实施步骤**:
```typescript
// 1. 在 app/page.tsx 中动态导入
import dynamic from 'next/dynamic';

// 2. 对大型组件使用 dynamic
const StatisticsPanel = dynamic(
  () => import('@/components/StatisticsPanel'),
  {
    loading: () => <Skeleton className="h-96 w-full" />,
    ssr: false  // 统计面板不需要 SSR
  }
);

const ComparePatients = dynamic(
  () => import('@/components/ComparePatients'),
  {
    loading: () => <div>Loading comparison...</div>,
    ssr: false
  }
);

// 3. Reports 页面也应用动态导入
const ReportDetailView = dynamic(
  () => import('@/components/ReportDetailView'),
  { ssr: true }  // 报告需要 SEO
);
```

**验证**:
- `npm run build` 后检查 chunks，确保分离出独立的 bundle
- 初始加载 JS 体积减少 30%+
- Lighthouse Performance 分数提升 10+

---

### Week 2: 完善 Next.js Image 使用

#### 任务 2.1: 全局替换 img 为 OptimizedImage ⏱️ 3-4小时
**影响文件**: 全局搜索 `<img` 的所有文件

**现状**: 只有 4 个文件使用 OptimizedImage，其他仍用普通 `<img>`

**实施步骤**:
```bash
# 1. 搜索所有使用 <img 的文件
grep -r "<img" components/ app/ --include="*.tsx" --include="*.jsx"

# 2. 逐个文件替换（预计 10-15 个文件）
# 优先替换：
# - UltrasoundViewer.tsx (已完成)
# - PatientCard.tsx
# - ReportView.tsx
# - Header.tsx 中的 logo

# 3. 模板：
import OptimizedImage from '@/components/OptimizedImage';

// 替换前
<img src={url} alt="desc" className="..." />

// 替换后
<OptimizedImage
  src={url}
  alt="desc"
  width={800}
  height={600}
  className="..."
/>
```

**验证**:
- 所有图片正常显示
- Network 面板检查，图片自动转换为 WebP
- 图片加载速度提升 40%+

---

#### 任务 2.2: 添加 Zod 数据验证 ⏱️ 2-3小时
**新建文件**: `lib/schemas.ts`

**现状**: 无运行时数据验证，可能引入无效数据

**实施步骤**:
```typescript
// 1. 安装 Zod
// npm install zod

// 2. 创建 lib/schemas.ts
import { z } from 'zod';

export const ConceptStateSchema = z.object({
  c1: z.number().min(0).max(100),
  c2: z.number().min(0).max(100),
  c3: z.number().min(0).max(100),
  c4: z.number().min(0).max(100),
  c5: z.number().min(0).max(100),
  c6: z.number().min(0).max(100),
  c7: z.number().min(0).max(100),
  differentiation: z.number().min(0).max(100),
  vascularInvasion: z.number().min(0).max(100),
  laurenType: z.number().min(0).max(100),
  tumorSize: z.number().min(0).max(100),
});

export const PatientSchema = z.object({
  id: z.string(),
  id_short: z.string(),
  image_url: z.string().url(),
  conceptState: ConceptStateSchema,
  clinical: z.object({
    age: z.number().min(0).max(120).optional(),
    gender: z.enum(['M', 'F', 'O']).optional(),
    // ...更多字段
  }).optional(),
});

// 3. 在 API 路由中使用
// app/api/patients/route.ts
export async function POST(req: Request) {
  const body = await req.json();

  // 验证数据
  const result = PatientSchema.safeParse(body);
  if (!result.success) {
    return NextResponse.json(
      { error: result.error.issues },
      { status: 400 }
    );
  }

  // 使用验证后的数据
  const patient = result.data;
  // ...
}
```

**验证**:
- 发送无效数据到 API，返回 400 错误
- 错误信息清晰指出字段问题
- 正常数据正常处理

---

## 🎯 中期计划（3-6周）- 功能增强

> **目标**: 完善用户体验，增强科研功能
> **预计工时**: 40-60 小时
> **优先级**: 🟡 中

### Week 3-4: 用户体验提升

#### 任务 3.1: 快捷键系统 ⏱️ 4-5小时
**新建文件**: `hooks/useKeyboardShortcuts.ts`, `components/ShortcutsHelp.tsx`

**实施步骤**:
```typescript
// 1. 创建快捷键 Hook
// hooks/useKeyboardShortcuts.ts
export const useKeyboardShortcuts = (shortcuts: ShortcutConfig[]) => {
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      shortcuts.forEach(({ key, ctrl, shift, handler }) => {
        if (
          e.key === key &&
          e.ctrlKey === !!ctrl &&
          e.shiftKey === !!shift
        ) {
          e.preventDefault();
          handler();
        }
      });
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [shortcuts]);
};

// 2. 在主页面中使用
// app/page.tsx
const shortcuts = useMemo(() => [
  { key: '1', handler: () => setViewMode('original') },
  { key: '2', handler: () => setViewMode('overlay') },
  { key: '3', handler: () => setViewMode('split') },
  { key: 'f', ctrl: true, handler: () => toggleFullscreen() },
  { key: 's', ctrl: true, handler: () => exportReport() },
  { key: '/', handler: () => setShowShortcutsHelp(true) },
], []);

useKeyboardShortcuts(shortcuts);

// 3. 创建帮助面板组件
// 按 "?" 键显示所有快捷键
```

**快捷键列表**:
- `1/2/3/4`: 切换视图模式
- `Space`: 切换原图/叠加
- `Ctrl+F`: 全屏
- `Ctrl+S`: 保存报告
- `Ctrl+E`: 导出图片
- `Ctrl+D`: 诊断面板
- `Ctrl+C`: 对比模式
- `?`: 显示帮助

**验证**:
- 所有快捷键功能正常
- 帮助面板美观易读
- 快捷键不与浏览器默认冲突

---

#### 任务 3.2: 响应式设计完善 ⏱️ 6-8小时
**文件**: 全局布局组件

**现状**: 仅基本的显示/隐藏，移动端体验差

**实施步骤**:
```typescript
// 1. 创建响应式 Hook
// hooks/useMediaQuery.ts
export const useMediaQuery = (query: string) => {
  const [matches, setMatches] = useState(false);

  useEffect(() => {
    const media = window.matchMedia(query);
    setMatches(media.matches);

    const listener = (e: MediaQueryListEvent) => setMatches(e.matches);
    media.addEventListener('change', listener);
    return () => media.removeEventListener('change', listener);
  }, [query]);

  return matches;
};

// 2. 主布局适配
// app/page.tsx
const isMobile = useMediaQuery('(max-width: 768px)');
const isTablet = useMediaQuery('(max-width: 1024px)');

return (
  <div className={cn(
    "flex",
    isMobile ? "flex-col" : "flex-row",
    isMobile ? "p-2" : "p-6"
  )}>
    {/* 移动端：垂直堆叠 */}
    {/* 桌面端：左右分栏 */}
    {isMobile ? (
      <>
        <PatientList className="w-full mb-4" />
        <UltrasoundViewer className="w-full" />
      </>
    ) : (
      <>
        <PatientList className="w-1/3" />
        <UltrasoundViewer className="w-2/3" />
      </>
    )}
  </div>
);

// 3. 触摸优化（移动端）
// - 增大点击区域（min-height: 44px）
// - 添加手势支持（滑动切换患者）
```

**验证**:
- 在 Chrome DevTools 中测试各种屏幕尺寸
- iPad/手机真机测试
- 触摸操作流畅

---

### Week 5-6: 科研功能增强

#### 任务 4.1: 批量操作功能 ⏱️ 5-6小时
**文件**: [components/PatientList.tsx](components/PatientList.tsx), 新建 `components/BatchActions.tsx`

**实施步骤**:
```typescript
// 1. 多选状态管理
const [selectedPatients, setSelectedPatients] = useState<Set<string>>(new Set());

// 2. 批量操作组件
const BatchActions = ({ selectedIds }: { selectedIds: Set<string> }) => {
  const handleBatchExport = async () => {
    const patients = Array.from(selectedIds).map(id => findPatient(id));
    await exportPatientsToCSV(patients);
    toast.success(`Exported ${selectedIds.size} patients`);
  };

  const handleBatchCompare = () => {
    if (selectedIds.size > 5) {
      toast.error('Maximum 5 patients for comparison');
      return;
    }
    router.push(`/compare?ids=${Array.from(selectedIds).join(',')}`);
  };

  return (
    <div className="batch-actions">
      <span>{selectedIds.size} selected</span>
      <Button onClick={handleBatchExport}>Export CSV</Button>
      <Button onClick={handleBatchCompare}>Compare</Button>
      <Button onClick={() => setSelectedPatients(new Set())}>Clear</Button>
    </div>
  );
};

// 3. 在列表中添加全选功能
<Checkbox
  checked={selectedPatients.size === patients.length}
  onChange={handleSelectAll}
/>
```

**支持的批量操作**:
- 批量导出 CSV
- 批量对比（最多 5 个）
- 批量标记为"高危"
- 批量添加到收藏

**验证**:
- 选择 10 个患者批量导出 CSV
- 对比 3 个患者
- 全选/取消全选功能正常

---

#### 任务 4.2: 收藏/书签功能 ⏱️ 3-4小时
**新建文件**: `lib/bookmarks.ts`, `components/BookmarkButton.tsx`

**实施步骤**:
```typescript
// 1. 本地存储管理
// lib/bookmarks.ts
export const bookmarkStore = {
  get: (): Set<string> => {
    const stored = localStorage.getItem('bookmarks');
    return new Set(stored ? JSON.parse(stored) : []);
  },

  add: (patientId: string) => {
    const bookmarks = bookmarkStore.get();
    bookmarks.add(patientId);
    localStorage.setItem('bookmarks', JSON.stringify([...bookmarks]));
  },

  remove: (patientId: string) => {
    const bookmarks = bookmarkStore.get();
    bookmarks.delete(patientId);
    localStorage.setItem('bookmarks', JSON.stringify([...bookmarks]));
  },

  has: (patientId: string) => bookmarkStore.get().has(patientId),
};

// 2. 收藏按钮组件
import { Star } from 'lucide-react';

const BookmarkButton = ({ patientId }: { patientId: string }) => {
  const [isBookmarked, setIsBookmarked] = useState(
    bookmarkStore.has(patientId)
  );

  const toggle = () => {
    if (isBookmarked) {
      bookmarkStore.remove(patientId);
    } else {
      bookmarkStore.add(patientId);
    }
    setIsBookmarked(!isBookmarked);
  };

  return (
    <button onClick={toggle}>
      <Star fill={isBookmarked ? 'gold' : 'none'} />
    </button>
  );
};

// 3. 在 PatientList 中添加"仅显示收藏"过滤
const [showBookmarksOnly, setShowBookmarksOnly] = useState(false);

const filteredPatients = useMemo(() => {
  let result = patients;
  if (showBookmarksOnly) {
    const bookmarks = bookmarkStore.get();
    result = result.filter(p => bookmarks.has(p.id));
  }
  // ...其他过滤逻辑
  return result;
}, [patients, showBookmarksOnly, /* ... */]);
```

**验证**:
- 收藏患者后刷新页面，收藏状态保留
- "仅显示收藏"过滤正常工作
- 收藏数量显示正确

---

## 🏗️ 长期计划（7-12周）- 质量保障

> **目标**: 代码质量、测试覆盖、长期维护性
> **预计工时**: 60-80 小时
> **优先级**: 🟢 低（但重要）

### Week 7-9: 测试体系建立

#### 任务 5.1: 单元测试框架搭建 ⏱️ 4-5小时
**新建文件**: `vitest.config.ts`, `__tests__/setup.ts`

**实施步骤**:
```bash
# 1. 安装测试依赖
npm install -D vitest @testing-library/react @testing-library/jest-dom \
  @testing-library/user-event @vitejs/plugin-react jsdom

# 2. 配置 vitest.config.ts
import { defineConfig } from 'vitest/config';
import react from '@vitejs/plugin-react';
import path from 'path';

export default defineConfig({
  plugins: [react()],
  test: {
    environment: 'jsdom',
    setupFiles: ['__tests__/setup.ts'],
    coverage: {
      provider: 'v8',
      reporter: ['text', 'html'],
      exclude: ['node_modules/', '__tests__/'],
    },
  },
  resolve: {
    alias: {
      '@': path.resolve(__dirname, './'),
    },
  },
});

# 3. 创建测试辅助函数
// __tests__/setup.ts
import '@testing-library/jest-dom';
import { cleanup } from '@testing-library/react';
import { afterEach } from 'vitest';

afterEach(() => {
  cleanup();
});
```

**验证**:
- `npm run test` 正常运行
- 测试报告生成

---

#### 任务 5.2: 核心逻辑单元测试 ⏱️ 15-20小时
**新建目录**: `__tests__/lib/`, `__tests__/components/`

**优先测试**:
```typescript
// 1. 诊断算法测试（最关键）
// __tests__/lib/diagnosis.test.ts
import { describe, it, expect } from 'vitest';
import { calculateDiagnosis } from '@/lib/diagnosis';

describe('calculateDiagnosis', () => {
  it('应正确计算 T4a 分期', () => {
    const state = {
      c1: 80, c3: 75, vascularInvasion: 90,
      // ...完整状态
    };
    const result = calculateDiagnosis(state);
    expect(result.tStage).toBe('T4a');
    expect(result.confidence.tStage).toBeGreaterThan(0.8);
  });

  it('应正确识别低风险患者', () => {
    const state = {
      c1: 20, c2: 15, c3: 10,
      // ...
    };
    const result = calculateDiagnosis(state);
    expect(result.riskLevel).toBe('low');
  });

  // ...更多测试用例（覆盖所有分期组合）
});

// 2. 工具函数测试
// __tests__/lib/export-utils.test.ts
describe('exportDataToCSV', () => {
  it('应正确格式化 CSV 数据', () => {
    const patients = [mockPatient1, mockPatient2];
    const csv = exportDataToCSV(patients);
    expect(csv).toContain('Patient ID,T-Stage,N-Stage');
    expect(csv.split('\n')).toHaveLength(3); // header + 2 rows
  });
});

// 3. React 组件测试
// __tests__/components/DiagnosisPanel.test.tsx
import { render, screen } from '@testing-library/react';

describe('DiagnosisPanel', () => {
  it('应显示诊断结果', () => {
    const mockDiagnosis = {
      tStage: 'T3',
      nStage: 'N1',
      confidence: { overall: 0.85 },
    };

    render(<DiagnosisPanel diagnosis={mockDiagnosis} />);

    expect(screen.getByText('T3')).toBeInTheDocument();
    expect(screen.getByText('N1')).toBeInTheDocument();
    expect(screen.getByText(/85%/)).toBeInTheDocument();
  });
});
```

**测试覆盖目标**:
- 诊断算法: 90%+
- 工具函数: 80%+
- React 组件: 60%+

**验证**:
- `npm run test:coverage` 显示覆盖率
- 所有关键路径有测试
- CI/CD 集成（可选）

---

### Week 10-12: 性能监控与优化

#### 任务 6.1: 性能监控集成 ⏱️ 3-4小时
**新建文件**: `lib/analytics.ts`

**实施步骤**:
```typescript
// 1. Web Vitals 监控
// lib/analytics.ts
import { getCLS, getFID, getFCP, getLCP, getTTFB } from 'web-vitals';

export const reportWebVitals = () => {
  getCLS(metric => console.log('CLS', metric));
  getFID(metric => console.log('FID', metric));
  getFCP(metric => console.log('FCP', metric));
  getLCP(metric => console.log('LCP', metric));
  getTTFB(metric => console.log('TTFB', metric));
};

// 2. 在 app/layout.tsx 中使用
useEffect(() => {
  reportWebVitals();
}, []);

// 3. 可选：集成 Sentry（错误监控）
// npm install @sentry/nextjs
// 仅在生产环境启用
```

**监控指标**:
- LCP (Largest Contentful Paint) < 2.5s
- FID (First Input Delay) < 100ms
- CLS (Cumulative Layout Shift) < 0.1
- TTFB (Time to First Byte) < 600ms

**验证**:
- Lighthouse 分数 > 90
- Chrome DevTools Performance 面板检查

---

#### 任务 6.2: 数据库查询优化（如适用）⏱️ 5-8小时

如果项目有后端数据库：
```typescript
// 1. 添加数据库索引
// 在患者 ID、创建时间、分期字段上
CREATE INDEX idx_patient_id ON patients(id);
CREATE INDEX idx_t_stage ON diagnoses(t_stage);

// 2. 实现数据分页 API
// app/api/patients/route.ts
export async function GET(req: Request) {
  const { searchParams } = new URL(req.url);
  const page = parseInt(searchParams.get('page') || '1');
  const limit = parseInt(searchParams.get('limit') || '50');

  const offset = (page - 1) * limit;

  // 使用 LIMIT/OFFSET 分页
  const patients = await db.query(
    'SELECT * FROM patients LIMIT $1 OFFSET $2',
    [limit, offset]
  );

  return NextResponse.json({
    patients,
    pagination: { page, limit, total },
  });
}

// 3. 前端无限滚动
// 使用 react-query 或 SWR
import { useInfiniteQuery } from '@tanstack/react-query';

const { data, fetchNextPage, hasNextPage } = useInfiniteQuery({
  queryKey: ['patients'],
  queryFn: ({ pageParam = 1 }) => fetchPatients(pageParam),
  getNextPageParam: (lastPage, pages) => lastPage.nextPage,
});
```

---

## 📊 里程碑与验收标准

### 短期里程碑（Week 2 结束）
- ✅ 虚拟滚动实现，PatientList 滚动流畅（60fps）
- ✅ 所有图片使用 OptimizedImage，加载速度提升 40%
- ✅ TypeScript 类型严格化，无类型错误
- ✅ 代码分割完成，初始加载减少 30%
- ✅ Zod 验证集成，API 数据安全

**验收**: Lighthouse Performance 分数 > 85

---

### 中期里程碑（Week 6 结束）
- ✅ 快捷键系统完整可用
- ✅ 移动端/平板响应式适配良好
- ✅ 批量操作功能（导出、对比）
- ✅ 收藏功能持久化

**验收**: 移动端可用性测试通过，用户反馈积极

---

### 长期里程碑（Week 12 结束）
- ✅ 测试覆盖率 > 70%
- ✅ 性能监控系统运行
- ✅ 文档完善（API 文档、用户手册）
- ✅ CI/CD 流程建立

**验收**: 代码质量门禁通过，可投入生产环境

---

## 🛠️ 技术债务清单

**需要同步解决的问题**:
1. **依赖更新** - 定期更新 Next.js、React 等核心依赖
2. **代码规范** - 统一代码风格（ESLint + Prettier）
3. **文档补充** - README、API 文档、组件文档
4. **安全审计** - 依赖安全扫描（npm audit）
5. **性能基准** - 建立性能基准测试，防止回退

---

## 🎯 成功指标

**量化目标**:
- Lighthouse Performance: 70 → 90+
- 首屏加载时间: 3s → 1.5s
- 测试覆盖率: 0% → 70%
- TypeScript 严格度: 85% → 95%
- 用户满意度: 建立反馈机制

**定性目标**:
- 代码可维护性显著提升
- 新功能开发速度加快
- 科研人员使用更便捷
- 论文发表质量提高

---

## 📝 实施建议

### 团队协作
- **每日站会**: 同步进度，识别阻塞
- **代码审查**: 所有改动需 PR + 至少 1 人审查
- **文档先行**: 重大改动先写设计文档

### 风险管理
- **特性开关**: 新功能用 feature flag 控制，可快速回滚
- **灰度发布**: 先在小范围用户测试
- **备份策略**: 重要数据改动前备份

### 持续改进
- **用户反馈**: 每周收集用户反馈
- **性能监控**: 每周检查 Lighthouse 报告
- **技术分享**: 每月技术分享会

---

## 🚨 注意事项

**禁止事项**:
- ❌ 不要一次性重构大量代码
- ❌ 不要在没有测试的情况下修改诊断算法
- ❌ 不要删除现有功能（除非有明确替代）
- ❌ 不要在生产环境直接测试

**最佳实践**:
- ✅ 每个任务独立分支开发
- ✅ 小步快跑，频繁集成
- ✅ 保持向后兼容
- ✅ 关键改动通知所有用户

---

*计划制定人: Claude Code*
*最后更新: 2026-01-25*
