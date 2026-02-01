"use client";

import { useSettings } from '@/contexts/SettingsContext';
import { exportImageForPublication } from '@/lib/export-utils';
import {
  AnnotationBbox,
  calculateDetectionOverlayStyle,
  calculateDistanceCm,
  extractAnnotationBbox,
  ImageMetrics
} from '@/lib/image-utils';
import { generatePeritumoralRingFromAnnotation } from '@/lib/morphology';
import { Patient } from '@/types';
import { Brain, ChevronLeft, ChevronRight, Columns, Eye, FileImage, Layers, LayoutGrid, Maximize2, Minimize2, RefreshCw, Ruler, Scan, Search, Undo2, Video, XCircle, ZoomIn } from 'lucide-react';
import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import toast from 'react-hot-toast';
import { OptimizedImage } from './OptimizedImage';
import { UnifiedRetrievalPanel } from './UnifiedRetrievalPanel';
import { VideoPlayer } from './VideoPlayer';

interface UltrasoundViewerProps {
  patient: Patient | null;
  siblingImages?: Patient[];
  onSelectSibling?: (patient: Patient) => void;
  candidates?: Patient[];
  onShowAnalysis?: () => void;
}

type ViewMode = 'original' | 'overlay' | 'heatmap' | 'split' | 'multi' | 'video' | 'retrieval';

export const UltrasoundViewer: React.FC<UltrasoundViewerProps> = ({ 
  patient, 
  siblingImages = [], 
  onSelectSibling, 
  candidates = [],
  onShowAnalysis 
}) => {
  const { t, language } = useSettings();
  const containerRef = useRef<HTMLDivElement>(null);
  const [mode, setMode] = useState<ViewMode>('original');
  
  // Image Adjustment State
  const [showControls, setShowControls] = useState(false);
  const [brightness, setBrightness] = useState(100);
  const [contrast, setContrast] = useState(100);
  
  // Zoom & Pan State
  const [scale, setScale] = useState(1);
  const [position, setPosition] = useState({ x: 0, y: 0 });
  const [isDragging, setIsDragging] = useState(false);
  const [startPos, setStartPos] = useState({ x: 0, y: 0 });

  // Measurement State
  const [isMeasuring, setIsMeasuring] = useState(false);
  const [measurements, setMeasurements] = useState<Array<{id: number, start: {x:number, y:number}, end: {x:number, y:number}}>>([]);
  const [activeMeasurement, setActiveMeasurement] = useState<{start: {x:number, y:number}, end: {x:number, y:number}} | null>(null);
  const [showDetectionBox, setShowDetectionBox] = useState(false);
  const [showRing, setShowRing] = useState(false);
  const [ringImageUrl, setRingImageUrl] = useState<string | null>(null);
  const [annotationBbox, setAnnotationBbox] = useState<AnnotationBbox | null>(null);
  const [imageMetrics, setImageMetrics] = useState<ImageMetrics | null>(null);
  const [zoomToROI, setZoomToROI] = useState(false);
  const imageWrapperRef = useRef<HTMLDivElement>(null);
  const imageRef = useRef<HTMLImageElement>(null);

  const resetAdjustments = () => {
      setBrightness(100);
      setContrast(100);
      setScale(1);
      setPosition({ x: 0, y: 0 });
      setMeasurements([]);
      setActiveMeasurement(null);
      setIsMeasuring(false);
      setShowRing(false);
      setZoomToROI(false);
  }
  
  // 计算 ROI 放大参数
  const roiZoomParams = useMemo(() => {
    if (!zoomToROI || !annotationBbox || !imageMetrics) return null;
    
    // ROI 在原始图像中的坐标
    const roiX = annotationBbox.x1;
    const roiY = annotationBbox.y1;
    const roiWidth = annotationBbox.x2 - annotationBbox.x1;
    const roiHeight = annotationBbox.y2 - annotationBbox.y1;
    
    // 添加 20% 的边距
    const padding = 0.2;
    const paddedWidth = roiWidth * (1 + padding * 2);
    const paddedHeight = roiHeight * (1 + padding * 2);
    const paddedX = roiX - roiWidth * padding;
    const paddedY = roiY - roiHeight * padding;
    
    // 计算需要的缩放比例（使 ROI 填充显示区域）
    const scaleX = imageMetrics.naturalWidth / paddedWidth;
    const scaleY = imageMetrics.naturalHeight / paddedHeight;
    const targetScale = Math.min(scaleX, scaleY, 4); // 最大 4x
    
    // 计算 ROI 中心点在原始图像中的位置
    const roiCenterX = paddedX + paddedWidth / 2;
    const roiCenterY = paddedY + paddedHeight / 2;
    
    // 计算偏移量（使 ROI 中心对齐到显示区域中心）
    const imageCenterX = imageMetrics.naturalWidth / 2;
    const imageCenterY = imageMetrics.naturalHeight / 2;
    
    // 显示尺寸下的偏移
    const offsetX = (imageCenterX - roiCenterX) * (imageMetrics.displayWidth / imageMetrics.naturalWidth);
    const offsetY = (imageCenterY - roiCenterY) * (imageMetrics.displayHeight / imageMetrics.naturalHeight);
    
    return {
      scale: targetScale,
      offsetX: offsetX * targetScale,
      offsetY: offsetY * targetScale
    };
  }, [zoomToROI, annotationBbox, imageMetrics]);
  
  // 切换 ROI 放大模式
  const toggleZoomToROI = useCallback(() => {
    if (!annotationBbox) return;
    
    if (zoomToROI) {
      // 退出 ROI 放大模式，恢复正常
      setZoomToROI(false);
      setScale(1);
      setPosition({ x: 0, y: 0 });
    } else {
      // 进入 ROI 放大模式
      setZoomToROI(true);
      if (roiZoomParams) {
        setScale(roiZoomParams.scale);
        setPosition({ x: roiZoomParams.offsetX, y: roiZoomParams.offsetY });
      }
    }
  }, [annotationBbox, zoomToROI, roiZoomParams]);
  
  // 当 roiZoomParams 变化且处于 ROI 模式时，更新缩放和位置
  useEffect(() => {
    if (zoomToROI && roiZoomParams) {
      setScale(roiZoomParams.scale);
      setPosition({ x: roiZoomParams.offsetX, y: roiZoomParams.offsetY });
    }
  }, [zoomToROI, roiZoomParams]);

  const updateImageMetrics = useCallback(() => {
    const img = imageRef.current;
    if (!img || !img.naturalWidth || !img.naturalHeight) {
      setImageMetrics(null);
      return;
    }
    setImageMetrics({
      displayWidth: img.offsetWidth,
      displayHeight: img.offsetHeight,
      naturalWidth: img.naturalWidth,
      naturalHeight: img.naturalHeight,
      offsetLeft: img.offsetLeft,
      offsetTop: img.offsetTop
    });
  }, []);

  useEffect(() => {
    updateImageMetrics();
  }, [patient, mode, updateImageMetrics]);

  useEffect(() => {
    window.addEventListener('resize', updateImageMetrics);
    return () => window.removeEventListener('resize', updateImageMetrics);
  }, [updateImageMetrics]);

  useEffect(() => {
    if (!annotationBbox) {
      setShowDetectionBox(false);
    }
  }, [annotationBbox]);


  useEffect(() => {
    if (!patient) {
      setAnnotationBbox(null);
      setRingImageUrl(null);
      return;
    }

    const controller = new AbortController();
    const loadAnnotations = async () => {
      try {
        const response = await fetch(patient.json_url, { signal: controller.signal });
        if (!response.ok) throw new Error('Annotation download failed');
        const payload = await response.json();
        const bbox = extractAnnotationBbox(payload.shapes);
        if (bbox) {
          setAnnotationBbox(bbox);
        } else {
          setAnnotationBbox(null);
        }
      } catch (error) {
        if ((error as any)?.name !== 'AbortError') {
          console.error('Failed to load ROI annotation', error);
          toast.error('Failed to load annotation data');
        }
        setAnnotationBbox(null);
      }
    };

    loadAnnotations();

    return () => controller.abort();
  }, [patient]);
  
  // Effect to generate peritumoral ring
  useEffect(() => {
    if (showRing && patient && patient.json_url && imageMetrics) {
      console.log('[Ring] Generating ring from annotation:', patient.json_url);
      console.log('[Ring] Image dimensions:', imageMetrics.naturalWidth, 'x', imageMetrics.naturalHeight);
      
      generatePeritumoralRingFromAnnotation(
        patient.json_url,
        imageMetrics.naturalWidth,
        imageMetrics.naturalHeight,
        20, // radius in pixels (~5mm)
        [255, 165, 0, 200] // Orange color
      )
        .then(url => {
           console.log('[Ring] Generated successfully, data URL length:', url.length);
           setRingImageUrl(url);
        })
        .catch(err => {
           console.error("[Ring] Failed to generate peritumoral ring", err);
           toast.error(language === 'zh' ? "生成瘤周环失败: " + err.message : "Failed to generate peritumoral ring: " + err.message);
           setShowRing(false);
        });
    } else if (!showRing) {
      setRingImageUrl(null);
    }
  }, [showRing, patient, imageMetrics, language]);

  const undoMeasurement = () => {
      setMeasurements(prev => prev.slice(0, -1));
  };

  // Zoom Handler
  const toggleFullscreen = () => {
    if (!document.fullscreenElement) {
      containerRef.current?.requestFullscreen();
    } else {
      document.exitFullscreen();
    }
  };

  // Keyboard Shortcuts
  useEffect(() => {
    const handleKeyPress = (e: KeyboardEvent) => {
      // Only handle if not typing in input
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;
      
      switch(e.key.toLowerCase()) {
        case '1':
          setMode('original');
          break;
        case '2':
          setMode('overlay');
          break;
        case '3':
          setMode('split');
          break;
        case '4':
          setMode('heatmap');
          break;
        case ' ':
          e.preventDefault();
          // Toggle between original and overlay
          setMode(mode === 'original' ? 'overlay' : 'original');
          break;
        case 'm':
          setIsMeasuring(!isMeasuring);
          break;
        case 'r':
          if (e.ctrlKey || e.metaKey) {
            e.preventDefault();
            resetAdjustments();
          }
          break;
        case 'f':
          if (e.ctrlKey || e.metaKey) {
            e.preventDefault();
            toggleFullscreen();
          }
          break;
      }
    };

    window.addEventListener('keydown', handleKeyPress);
    return () => window.removeEventListener('keydown', handleKeyPress);
  }, [mode, isMeasuring]);

  const handleWheel = (e: React.WheelEvent) => {
    if (mode === 'split') return; // Disable zoom in split mode for now
    e.preventDefault();
    const delta = -e.deltaY * 0.001;
    const newScale = Math.min(Math.max(1, scale + delta), 5); // Limit zoom 1x to 5x
    setScale(newScale);
  };

  // Mouse Handlers (Pan & Measure)
  const handleMouseDown = (e: React.MouseEvent) => {
      if (mode === 'split') return;
      
      // Measurement Logic (Click & Move & Click)
    // Transform coordinates to be relative to the image
    if (isMeasuring && imageMetrics) {
      // If we are already measuring (activeMeasurement exists), this click ends it
      if (activeMeasurement) {
        const dx = activeMeasurement.end.x - activeMeasurement.start.x;
        const dy = activeMeasurement.end.y - activeMeasurement.start.y;
        // Minimum length check
        if (Math.sqrt(dx*dx + dy*dy) > 5) {
             setMeasurements([...measurements, { id: Date.now(), ...activeMeasurement }]);
        }
        setActiveMeasurement(null);
      } else {
        // Start new measurement
        // Need to calculate coordinates relative to the image content, considering offset
        // Coordinate transformation:
        // Mouse (Screen) -> Container (Rect) -> Image Content (Offset) -> Scaled Image?
        // Actually, we want to draw on the image plane.
        // Since we are putting the SVG inside the transformed container, the coordinates 
        // should be relative to the transformed container's origin (0,0).
        // However, the image has an offset within that container (due to flex center).
        
        const rect = e.currentTarget.getBoundingClientRect();
        // Mouse position relative to the container (which is transformed)
        // e.currentTarget is the div with onMouseDown
        
        // Wait, if we move SVG inside, we need event listener on the container?
        // Let's keep event listener on the wrapper div.
        
        // Correct logic:
        // 1. Get mouse pos relative to the wrapper div.
        // 2. Subtract image offset (to make it relative to image top-left).
        // 3. Store these coordinates.
        
        // Note: e.clientX is screen space. rect.left is screen space of wrapper.
        const x = e.clientX - rect.left - (imageMetrics.offsetLeft || 0);
        const y = e.clientY - rect.top - (imageMetrics.offsetTop || 0);
        
        setActiveMeasurement({ start: {x, y}, end: {x, y} });
      }
      return;
    }

    // Pan Logic
      if (scale > 1) {
        setIsDragging(true);
        setStartPos({ x: e.clientX - position.x, y: e.clientY - position.y });
      }
  };

  const handleMouseMove = (e: React.MouseEvent) => {
      if (mode === 'split') return;

      // Measurement Logic
      if (isMeasuring && activeMeasurement && imageMetrics) {
        const rect = e.currentTarget.getBoundingClientRect();
        const x = e.clientX - rect.left - (imageMetrics.offsetLeft || 0);
        const y = e.clientY - rect.top - (imageMetrics.offsetTop || 0);
        setActiveMeasurement({ ...activeMeasurement, end: {x, y} });
        return;
      }

      // Pan Logic
      if (isDragging) {
        setPosition({
            x: e.clientX - startPos.x,
            y: e.clientY - startPos.y
        });
      }
  };

  const handleMouseUp = () => {
      // For Click-Move-Click, mouse up doesn't end measurement
      // It only matters for dragging/panning
      setIsDragging(false);
  };

  // Calculate Distance (Pixels -> approx CM)
  // Assumption: 40px ~= 1cm for display purposes
  const getDistance = (p1: {x:number, y:number}, p2: {x:number, y:number}) => {
    return calculateDistanceCm(p1, p2, 40);
  }

  const detectionOverlayStyle = useMemo(() => 
    calculateDetectionOverlayStyle(annotationBbox, imageMetrics), 
    [annotationBbox, imageMetrics]
  );

  const detectionSummary = useMemo(() => {
    if (!annotationBbox) return null;
    const widthPx = Math.max(0, annotationBbox.x2 - annotationBbox.x1);
    const heightPx = Math.max(0, annotationBbox.y2 - annotationBbox.y1);
    return {
      widthCm: (widthPx / 40).toFixed(1),
      heightCm: (heightPx / 40).toFixed(1)
    };
  }, [annotationBbox]);

  if (!patient) {
    return (
      <div className="flex-1 flex flex-col items-center justify-center text-gray-600 bg-black medical-grid">
        <div className="p-6 rounded-full bg-[#111] border border-white/5 shadow-2xl">
           <Scan size={48} className="opacity-40 text-blue-500" />
        </div>
        <span className="text-[10px] font-mono uppercase tracking-[0.3em] opacity-40 mt-4">{t.viewer.noData}</span>
      </div>
    );
  }

  // 图片加载状态
  const [imageLoading, setImageLoading] = useState(true);

  const getImageUrl = (m: ViewMode) => {
    switch (m) {
      case 'overlay': return patient.overlay_url;
      case 'heatmap': return patient.overlay_url;
      default: return patient.image_url;
    }
  };

  const getModeLabel = () => {
      if (mode === 'retrieval') return language === 'zh' ? '相似病例检索' : 'CASE RETRIEVAL';
      if (mode === 'split') return 'SPLIT COMPARISON';
      if (mode === 'multi') return `MULTI-IMAGE (${siblingImages.length})`;
      if (mode === 'video') return `VIDEO (${patient?.video_urls?.length || 0})`;
      if (mode === 'original') return t.viewer.bmode;
      if (mode === 'overlay') return t.viewer.mask;
      return t.viewer.heatmap;
  }
  
  // 当前图片在兄弟图片中的索引
  const currentImageIndex = useMemo(() => {
    if (!patient) return -1;
    return siblingImages.findIndex(p => p.id === patient.id);
  }, [patient, siblingImages]);
  
  // 导航到上一张/下一张
  const navigateImage = useCallback((direction: 'prev' | 'next') => {
    if (!onSelectSibling || siblingImages.length <= 1) return;
    const newIndex = direction === 'prev' 
      ? (currentImageIndex - 1 + siblingImages.length) % siblingImages.length
      : (currentImageIndex + 1) % siblingImages.length;
    onSelectSibling(siblingImages[newIndex]);
  }, [currentImageIndex, siblingImages, onSelectSibling]);

  const getStatusColor = () => {
      if (mode === 'original') return 'bg-blue-500 text-blue-500';
      if (mode === 'overlay') return 'bg-amber-500 text-amber-500';
      if (mode === 'split') return 'bg-purple-500 text-purple-500';
      if (mode === 'retrieval') return 'bg-indigo-500 text-indigo-500';
      if (mode === 'video') return 'bg-rose-500 text-rose-500';
      return 'bg-red-500 text-red-500';
  }

  // Apply filters dynamically
  const imgStyle = {
      filter: `brightness(${brightness}%) contrast(${contrast}%)`
  };

  return (
    <div ref={containerRef} className="flex flex-col h-full w-full bg-black relative group select-none overflow-hidden medical-grid">
      
      {/* Background Scanning Effect */}
      <div className="absolute inset-0 pointer-events-none opacity-[0.03] z-0">
        <div className="absolute inset-0 bg-[radial-gradient(circle_at_center,_var(--tw-gradient-from)_0%,_transparent_100%)] from-blue-500/20"></div>
      </div>

      {/* Clinical Dashboard Floating Overlay */}
      {patient?.clinical && mode !== 'retrieval' && mode !== 'video' && (
        <div className="absolute bottom-6 right-6 z-40 animate-in slide-in-from-bottom-4 duration-1000">
           <div className="bg-[#0a0a0c]/80 backdrop-blur-xl border border-white/10 rounded-2xl p-4 shadow-2xl max-w-[280px] group/clin transition-all hover:max-w-[320px] hover:bg-[#0a0a0c]/95">
              <div className="flex items-center justify-between mb-3">
                 <div className="flex items-center gap-2">
                    <div className="w-1.5 h-1.5 bg-blue-500 rounded-full shadow-[0_0_8px_#3b82f6]"></div>
                    <span className="text-[10px] font-black text-gray-400 uppercase tracking-widest">{language === 'zh' ? '关键临床指标' : 'CRITICAL CLINICAL'}</span>
                 </div>
                 <div className="text-[8px] font-black text-blue-500/60 uppercase font-mono tracking-tighter">Verified</div>
              </div>
              
              <div className="grid grid-cols-2 gap-3">
                 <div className="bg-white/5 rounded-xl p-2.5 border border-white/5 transition-colors hover:bg-white/10">
                    <div className="text-[8px] font-black text-gray-600 uppercase mb-1">CEA</div>
                    <div className={`text-sm font-black font-mono ${patient.clinical.biomarkers.cea_positive ? 'text-red-400' : 'text-emerald-400'}`}>
                      {patient.clinical.biomarkers.cea || '--'} <span className="text-[8px] opacity-60">ng/ml</span>
                    </div>
                 </div>
                 <div className="bg-white/5 rounded-xl p-2.5 border border-white/5 transition-colors hover:bg-white/10">
                    <div className="text-[8px] font-black text-gray-600 uppercase mb-1">Tumor Size</div>
                    <div className="text-sm font-black font-mono text-gray-200">
                      {patient.clinical.tumorSize.length}×{patient.clinical.tumorSize.thickness} <span className="text-[8px] opacity-60">cm</span>
                    </div>
                 </div>
              </div>
              
              <div className="mt-3 pt-3 border-t border-white/5 flex items-center justify-between">
                 <div className="flex flex-col">
                    <div className="text-[8px] font-black text-gray-600 uppercase tracking-tighter">{language === 'zh' ? '术前临床决策' : 'Clinical Verdict'}</div>
                    <div className={`text-[10px] font-black mt-0.5 ${patient.clinical.biomarkers.cea_positive || (patient.clinical.tumorSize?.length ?? 0) > 5 ? 'text-amber-400' : 'text-emerald-400'}`}>
                      {patient.clinical.biomarkers.cea_positive || (patient.clinical.tumorSize?.length ?? 0) > 5 
                        ? (language === 'zh' ? '⚠️ 提示高侵袭风险' : '⚠️ HIGH RISK') 
                        : (language === 'zh' ? '✓ 常规风险评估' : '✓ STABLE')}
                    </div>
                 </div>
                 <div className="w-8 h-8 rounded-lg bg-blue-500/10 border border-blue-500/20 flex items-center justify-center text-blue-400 shadow-inner">
                    <Brain size={14} className="animate-pulse" />
                 </div>
              </div>
           </div>
        </div>
      )}
      <div className="absolute top-0 left-0 w-full z-20 p-6 flex justify-between items-start bg-linear-to-b from-black/95 via-black/40 to-transparent pointer-events-none">
        <div className="flex flex-col gap-1.5 animate-in slide-in-from-top-4 duration-700">
           <div className="flex items-center gap-3">
              <div className={`w-1.5 h-1.5 rounded-full shadow-[0_0_12px_currentColor] transition-colors duration-1000 ${getStatusColor()}`}></div>
              <span className="text-[11px] font-black text-gray-100 tracking-[0.2em] drop-shadow-lg font-mono uppercase">
                {getModeLabel()}
              </span>
           </div>
           <div className="flex items-center gap-3 ml-4 opacity-60">
              <span className="text-[9px] font-mono text-gray-400 tracking-wider">
                UID: {patient.id_short}
              </span>
              <div className="w-px h-2 bg-white/10"></div>
              <span className="text-[9px] font-mono text-blue-500 uppercase tracking-tighter">
                {language === 'zh' ? '实时渲染' : 'LIVE_RENDER'}
              </span>
           </div>
        </div>
        
        <div className="flex flex-col items-end gap-1.5 animate-in slide-in-from-top-4 duration-700">
           <div className="flex gap-3 text-[9px] font-mono text-gray-400 uppercase tracking-tighter">
              <span>MI: 0.9</span>
              <span>TIS: 0.4</span>
           </div>
           <div className="flex gap-2 text-[10px] font-black font-mono text-blue-400/80 uppercase">
              <span>Gn: {Math.floor(brightness * 0.6)}dB</span>
              <span>DR: {Math.floor(contrast * 0.8)}</span>
           </div>
           {detectionSummary && (
             <div className="px-2 py-0.5 bg-emerald-500/10 border border-emerald-500/20 rounded text-[9px] font-black text-emerald-400 font-mono tracking-widest mt-1">
               ROI: {detectionSummary.widthCm}x{detectionSummary.heightCm}cm
             </div>
           )}
        </div>
      </div>

      {/* Adjustment Sliders (Floating Right) */}
      <div className={`absolute right-14 top-1/2 -translate-y-1/2 z-30 flex flex-col gap-4 transition-all duration-300 ${showControls ? 'opacity-100 translate-x-0' : 'opacity-0 translate-x-4 pointer-events-none'}`}>
         <div className="bg-black/90 backdrop-blur-md border border-white/10 p-4 rounded-xl flex flex-col gap-6 shadow-2xl">
            <div className="flex flex-col gap-2 items-center group/slider">
                <span className="text-[9px] font-bold text-gray-500 uppercase tracking-wider group-hover/slider:text-blue-400 transition-colors">Brightness</span>
                <div className="h-32 w-1.5 bg-white/10 rounded-full relative cursor-pointer hover:bg-white/20 transition-colors">
                    <input 
                        type="range" min="50" max="150" 
                        value={brightness} 
                        onChange={(e) => setBrightness(Number(e.target.value))}
                        className="absolute inset-0 w-full h-full opacity-0 cursor-pointer z-10"
                        style={{ writingMode: 'vertical-lr', direction: 'rtl' }}
                    />
                    <div className="absolute bottom-0 left-0 w-full bg-blue-500 rounded-full pointer-events-none" style={{ height: `${(brightness - 50)}%` }}></div>
                    <div className="absolute left-1/2 -translate-x-1/2 w-3 h-3 bg-white rounded-full shadow-lg pointer-events-none transition-all" style={{ bottom: `calc(${(brightness - 50)}% - 6px)` }}></div>
                </div>
            </div>
            <div className="flex flex-col gap-2 items-center group/slider">
                <span className="text-[9px] font-bold text-gray-500 uppercase tracking-wider group-hover/slider:text-blue-400 transition-colors">Contrast</span>
                <div className="h-32 w-1.5 bg-white/10 rounded-full relative cursor-pointer hover:bg-white/20 transition-colors">
                    <input 
                        type="range" min="50" max="150" 
                        value={contrast} 
                        onChange={(e) => setContrast(Number(e.target.value))}
                        className="absolute inset-0 w-full h-full opacity-0 cursor-pointer z-10"
                        style={{ writingMode: 'vertical-lr', direction: 'rtl' }}
                    />
                    <div className="absolute bottom-0 left-0 w-full bg-blue-500 rounded-full pointer-events-none" style={{ height: `${(contrast - 50)}%` }}></div>
                    <div className="absolute left-1/2 -translate-x-1/2 w-3 h-3 bg-white rounded-full shadow-lg pointer-events-none transition-all" style={{ bottom: `calc(${(contrast - 50)}% - 6px)` }}></div>
                </div>
            </div>
            <button onClick={resetAdjustments} className="p-2 text-gray-500 hover:text-white bg-white/5 hover:bg-white/10 rounded-full transition-all" title="Reset">
                <RefreshCw size={12} />
            </button>
         </div>
      </div>

      {/* Main Image Area */}
      <div className="flex-1 flex items-center justify-center overflow-hidden p-4 relative z-10 bg-black">
        
        {/* Multi-Image Navigation (when multiple images exist) */}
        {siblingImages.length > 1 && mode !== 'multi' && (
          <div className="absolute bottom-20 left-1/2 -translate-x-1/2 z-30 flex items-center gap-3 bg-black/80 backdrop-blur border border-white/10 rounded-full px-4 py-2">
            <button 
              onClick={() => navigateImage('prev')}
              className="p-1 text-gray-400 hover:text-white transition-colors"
            >
              <ChevronLeft size={16} />
            </button>
            <div className="flex items-center gap-1.5">
              {siblingImages.map((img, idx) => (
                <button
                  key={img.id}
                  onClick={() => onSelectSibling?.(img)}
                  className={`w-2 h-2 rounded-full transition-all ${
                    img.id === patient?.id 
                      ? 'bg-blue-500 scale-125' 
                      : 'bg-gray-600 hover:bg-gray-400'
                  }`}
                  title={img.id_short}
                />
              ))}
            </div>
            <button 
              onClick={() => navigateImage('next')}
              className="p-1 text-gray-400 hover:text-white transition-colors"
            >
              <ChevronRight size={16} />
            </button>
            <span className="text-[10px] text-gray-500 font-mono ml-1">
              {currentImageIndex + 1}/{siblingImages.length}
            </span>
          </div>
        )}
        
        {/* Image Container */}
        {mode === 'retrieval' ? (
          /* Retrieval Mode */
          <div className="w-full h-full">
            <UnifiedRetrievalPanel patient={patient} language={language} candidates={candidates} layout="full" clinicalData={patient?.clinical || undefined} />
          </div>
        ) : mode === 'video' ? (
          /* Video Mode */
          <div className="w-full h-full">
            <VideoPlayer 
              videos={patient?.video_urls || []} 
              language={language}
            />
          </div>
        ) : mode === 'multi' && siblingImages.length > 1 ? (
          /* Multi-Image Mode: Grid View */
          <div className={`grid w-full h-full gap-2 p-2 ${
            siblingImages.length <= 2 ? 'grid-cols-2' :
            siblingImages.length <= 4 ? 'grid-cols-2' :
            siblingImages.length <= 6 ? 'grid-cols-3' :
            'grid-cols-4'
          }`}>
            {siblingImages.map((img, idx) => (
              <div 
                key={img.id}
                onClick={() => onSelectSibling?.(img)}
                className={`relative flex items-center justify-center bg-[#0a0a0a] rounded-lg overflow-hidden cursor-pointer transition-all hover:ring-2 hover:ring-blue-500/50 ${
                  img.id === patient?.id ? 'ring-2 ring-blue-500' : ''
                }`}
              >
                <OptimizedImage 
                  src={img.image_url} 
                  alt={img.id_short} 
                  className="max-h-full max-w-full object-contain"
                  priority={idx < 4}
                />
                {/* Overlay if available */}
                {img.overlay_transparent_url && (
                  <div className="absolute inset-0 flex items-center justify-center pointer-events-none">
                    <OptimizedImage 
                      src={img.overlay_transparent_url} 
                      alt="Overlay" 
                      className="max-h-full max-w-full object-contain opacity-80"
                      silentError={true}
                    />
                  </div>
                )}
                {/* Label */}
                <div className="absolute bottom-1 left-1 right-1 flex items-center justify-between">
                  <span className={`text-[8px] font-bold px-1.5 py-0.5 rounded ${
                    img.id === patient?.id 
                      ? 'bg-blue-500 text-white' 
                      : 'bg-black/60 text-gray-300'
                  }`}>
                    {img.id_short}
                  </span>
                  {idx + 1 <= siblingImages.length && (
                    <span className="text-[8px] font-mono text-gray-500 bg-black/60 px-1 rounded">
                      {idx + 1}/{siblingImages.length}
                    </span>
                  )}
                </div>
              </div>
            ))}
          </div>
        ) : mode === 'split' ? (
          /* Split Mode: Side by Side */
          <div className="grid grid-cols-2 w-full h-full gap-1">
            {/* Left: Original Image */}
            <div className="relative flex items-center justify-center bg-black">
              <OptimizedImage 
                ref={imageRef}
                onLoad={updateImageMetrics}
                src={patient.image_url} 
                alt="Source" 
                style={imgStyle}
                className="max-h-full max-w-full object-contain shadow-2xl pointer-events-none"
                priority={!!patient}
              />
              <span className="absolute bottom-2 left-2 text-[9px] font-bold text-blue-400 bg-black/40 backdrop-blur-sm px-1.5 py-0.5 rounded border border-blue-500/20">
                SOURCE
              </span>
              <div className="absolute right-0 top-1/4 bottom-1/4 w-px bg-linear-to-b from-transparent via-white/10 to-transparent"></div>
            </div>

            {/* Right: Original + Overlay */}
            <div className="relative flex items-center justify-center bg-black">
              {patient.overlay_transparent_url || patient.overlay_url ? (
                <>
                  {/* Base Image */}
                  <OptimizedImage 
                    src={patient.image_url} 
                    alt="Base" 
                    style={imgStyle}
                    className="max-h-full max-w-full object-contain shadow-2xl pointer-events-none"
                    priority={!!patient}
                  />
                  {/* Overlay */}
                  <div className="absolute inset-0 w-full h-full flex items-center justify-center pointer-events-none z-10">
                    <OptimizedImage 
                      src={patient.overlay_transparent_url || patient.overlay_url} 
                      alt="AI Segmentation" 
                      className="max-h-full max-w-full object-contain"
                      style={{ opacity: 1 }}
                      silentError={true}
                    />
                  </div>
                  {/* Peritumoral Ring */}
                  {ringImageUrl && (
                    <div className="absolute inset-0 w-full h-full flex items-center justify-center pointer-events-none z-20">
                      <OptimizedImage 
                        src={ringImageUrl} 
                        alt="Peritumoral Ring" 
                        className="max-h-full max-w-full object-contain animate-in fade-in duration-500"
                        style={{ opacity: 1 }}
                        silentError={true}
                      />
                    </div>
                  )}
                  {/* Detection Box */}
                  {showDetectionBox && detectionOverlayStyle && (
                    <div
                      className="absolute border-2 border-emerald-300 rounded-md pointer-events-none shadow-2xl"
                      style={{
                        ...detectionOverlayStyle,
                        zIndex: 30
                      }}
                    >
                      <span className="absolute top-0 right-0 text-[8px] font-mono bg-black/70 text-emerald-100 px-1 rounded-bl">
                        {t.viewer.detection_box}
                      </span>
                    </div>
                  )}
                  <span className="absolute bottom-2 left-2 text-[9px] font-bold text-emerald-400 bg-black/40 backdrop-blur-sm px-1.5 py-0.5 rounded border border-emerald-500/20 z-20">
                    AI SEGMENTATION
                  </span>
                </>
              ) : (
                <div className="flex flex-col items-center justify-center text-gray-500">
                  <Scan size={32} className="opacity-40 mb-2" />
                  <span className="text-xs">{language === 'zh' ? '分割图像不可用' : 'Segmentation image unavailable'}</span>
                </div>
              )}
            </div>
          </div>
        ) : (
          /* Normal Mode: Single Image */
          <div 
            className="flex w-full h-full items-center justify-center transition-all duration-500 gap-4"
            onWheel={handleWheel}
            onMouseDown={handleMouseDown}
            onMouseMove={handleMouseMove}
            onMouseUp={handleMouseUp}
            onMouseLeave={handleMouseUp}
            style={{
              cursor: isDragging ? 'grabbing' : (isMeasuring ? 'crosshair' : (scale > 1 ? 'grab' : 'default'))
            }}
          >
            <div
              ref={imageWrapperRef}
              id="publication-export-area"
              className="relative"
              style={{
                transform: `scale(${scale}) translate(${position.x / scale}px, ${position.y / scale}px)`,
                transition: isDragging ? 'none' : 'transform 0.2s' 
              }}
            >
              <div className="relative">
                {mode === 'overlay' ? (
                  <>
                    <OptimizedImage 
                      ref={imageRef}
                      onLoad={updateImageMetrics}
                      src={patient.image_url} 
                      alt="Base" 
                      style={imgStyle}
                      className="max-h-full max-w-full object-contain shadow-2xl pointer-events-none"
                      priority={!!patient}
                    />
                    <div className="absolute inset-0 w-full h-full flex items-center justify-center pointer-events-none z-10">
                        <OptimizedImage 
                        src={patient.overlay_transparent_url || patient.overlay_url} 
                        alt="Overlay" 
                        className="max-h-full max-w-full object-contain"
                        style={{ opacity: 1 }}
                        silentError={true}
                        />
                    </div>
                    {/* Peritumoral Ring */}
                    {ringImageUrl && (
                        <div className="absolute inset-0 w-full h-full flex items-center justify-center pointer-events-none z-20">
                            <OptimizedImage 
                            src={ringImageUrl} 
                            alt="Peritumoral Ring" 
                            className="max-h-full max-w-full object-contain animate-in fade-in duration-500"
                            style={{ opacity: 1 }}
                            silentError={true}
                            />
                        </div>
                    )}
                  </>
                ) : (
                  <OptimizedImage 
                    ref={imageRef}
                    onLoad={updateImageMetrics}
                    src={getImageUrl(mode)} 
                    alt="View" 
                    style={mode === 'original' ? imgStyle : {}}
                    className={`max-h-full max-w-full object-contain shadow-2xl pointer-events-none
                      ${mode === 'heatmap' ? 'contrast-125 brightness-110 hue-rotate-15 saturate-150' : ''}
                    `}
                    priority={!!patient}
                  />
                )}

                {/* Measurement Overlay - Moved INSIDE the scaled container */}
                {/* Note: We need to apply offset because the SVG is now relative to the image WRAPPER (div.relative) */}
                {/* But our coordinates are relative to the IMAGE itself. */}
                {/* So we position the SVG to match the image exactly? */}
                {/* No, simpler: SVG fills the wrapper, and we add offset to coordinates. */}
                {(measurements.length > 0 || activeMeasurement) && imageMetrics && (
                    <svg 
                        className="absolute inset-0 w-full h-full pointer-events-none z-20 overflow-visible"
                        style={{
                            left: imageMetrics.offsetLeft || 0,
                            top: imageMetrics.offsetTop || 0,
                            width: imageMetrics.displayWidth,
                            height: imageMetrics.displayHeight
                        }}
                    >
                        <defs>
                            <marker id="arrow" viewBox="0 0 10 10" refX="5" refY="5" markerWidth="4" markerHeight="4" orient="auto-start-reverse">
                            <path d="M 0 0 L 10 5 L 0 10 z" fill="#fbbf24" />
                            </marker>
                        </defs>
                        
                        {/* Completed Measurements */}
                        {measurements.map(m => (
                            <g key={m.id}>
                                <line 
                                    x1={m.start.x} 
                                    y1={m.start.y} 
                                    x2={m.end.x} 
                                    y2={m.end.y} 
                                    stroke="#fbbf24" 
                                    strokeWidth="2" // Scale stroke width inversely?
                                    strokeDasharray="4 4"
                                    markerStart="url(#arrow)"
                                    markerEnd="url(#arrow)"
                                    className="drop-shadow-[0_1px_2px_rgba(0,0,0,0.8)]"
                                    vectorEffect="non-scaling-stroke"
                                />
                                {/* Endpoints */}
                                <circle cx={m.start.x} cy={m.start.y} r="3" fill="#fbbf24" className="drop-shadow-md" />
                                <circle cx={m.end.x} cy={m.end.y} r="3" fill="#fbbf24" className="drop-shadow-md" />
                                
                                <text 
                                    x={(m.start.x + m.end.x) / 2} 
                                    y={(m.start.y + m.end.y) / 2 - 10} 
                                    fill="#fbbf24" 
                                    fontSize="14" 
                                    fontFamily="monospace" 
                                    fontWeight="bold"
                                    textAnchor="middle"
                                    className="drop-shadow-[0_1px_2px_rgba(0,0,0,0.8)]"
                                >
                                    {getDistance(m.start, m.end)} cm
                                </text>
                            </g>
                        ))}

                        {/* Active Measurement */}
                        {activeMeasurement && (
                            <g>
                                <line 
                                    x1={activeMeasurement.start.x} 
                                    y1={activeMeasurement.start.y} 
                                    x2={activeMeasurement.end.x} 
                                    y2={activeMeasurement.end.y} 
                                    stroke="#fbbf24" 
                                    strokeWidth="2" 
                                    strokeDasharray="4 4"
                                    markerStart="url(#arrow)"
                                    markerEnd="url(#arrow)"
                                    className="drop-shadow-[0_1px_2px_rgba(0,0,0,0.8)] opacity-80"
                                    vectorEffect="non-scaling-stroke"
                                />
                                <circle cx={activeMeasurement.start.x} cy={activeMeasurement.start.y} r="3" fill="#fbbf24" className="animate-pulse" />
                                <circle cx={activeMeasurement.end.x} cy={activeMeasurement.end.y} r="3" fill="#fbbf24" />

                                <text 
                                    x={(activeMeasurement.start.x + activeMeasurement.end.x) / 2} 
                                    y={(activeMeasurement.start.y + activeMeasurement.end.y) / 2 - 10} 
                                    fill="#fbbf24" 
                                    fontSize="14" 
                                    fontFamily="monospace" 
                                    fontWeight="bold"
                                    textAnchor="middle"
                                    className="drop-shadow-[0_1px_2px_rgba(0,0,0,0.8)]"
                                >
                                    {getDistance(activeMeasurement.start, activeMeasurement.end)} cm
                                </text>
                            </g>
                        )}
                    </svg>
                )}
              </div>
              {showDetectionBox && detectionOverlayStyle && (
                <div
                  className="absolute border-2 border-emerald-300 rounded-md pointer-events-none shadow-2xl"
                  style={{
                    ...detectionOverlayStyle,
                    zIndex: 30
                  }}
                >
                  <span className="absolute top-0 right-0 text-[8px] font-mono bg-black/70 text-emerald-100 px-1 rounded-bl">
                    {t.viewer.detection_box}
                  </span>
                </div>
              )}
            </div>
            {scale > 1 && (
              <div className="absolute top-4 right-4 bg-black/50 px-2 py-1 rounded text-[9px] font-mono text-blue-400 border border-blue-500/30">
                {scale.toFixed(1)}x
              </div>
            )}
          </div>
        )}

        {/* Measurement Overlay REMOVED FROM HERE */}

        {/* Measurement Controls (Contextual) */}
        {isMeasuring && (
                <div className="absolute top-4 right-14 flex gap-2 z-30">
                    <button 
                        onClick={undoMeasurement}
                        disabled={measurements.length === 0}
                        className="bg-black/80 backdrop-blur border border-white/10 text-white p-2 rounded-full shadow-lg hover:bg-white/10 disabled:opacity-30 disabled:cursor-not-allowed transition-all"
                        title="Undo Last Measurement"
                    >
                        <Undo2 size={14} />
                    </button>
                    <button 
                        onClick={() => setMeasurements([])}
                        disabled={measurements.length === 0}
                        className="bg-black/80 backdrop-blur border border-white/10 text-red-400 p-2 rounded-full shadow-lg hover:bg-red-500/20 disabled:opacity-30 disabled:cursor-not-allowed transition-all"
                        title="Clear All"
                    >
                        <XCircle size={14} />
                    </button>
                </div>
        )}

        {/* Ruler Scale */}
        <div className="absolute right-4 top-20 bottom-20 w-6 border-l border-white/20 flex flex-col justify-between py-2 pointer-events-none">
          {[...Array(10)].map((_, i) => (
             <div key={i} className="w-2 border-t border-white/40 relative">
                {i % 2 === 0 && <span className="absolute right-3 -top-1.5 text-[8px] font-mono text-white/40">{i}cm</span>}
             </div>
          ))}
        </div>

      </div>

      {/* Keyboard Shortcuts Hint */}
      <div className="absolute bottom-4 left-4 z-30 bg-black/60 backdrop-blur border border-white/10 rounded-lg p-2 text-[9px] text-gray-500 font-mono opacity-0 group-hover:opacity-100 transition-opacity pointer-events-none">
        <div className="space-y-0.5">
          <div><kbd className="px-1 py-0.5 bg-white/10 rounded">1-4</kbd> Views</div>
          <div><kbd className="px-1 py-0.5 bg-white/10 rounded">Space</kbd> Toggle</div>
          <div><kbd className="px-1 py-0.5 bg-white/10 rounded">M</kbd> Measure</div>
        </div>
      </div>

      {/* Toolbar - Pro Research Design */}
      <div className="absolute top-6 left-1/2 -translate-x-1/2 z-30 transition-all duration-700 opacity-0 group-hover:opacity-100 translate-y-2 group-hover:translate-y-0">
        <div className="flex items-center gap-2 p-1.5 bg-[#0a0a0c]/80 backdrop-blur-2xl border border-white/10 rounded-2xl shadow-[0_20px_80px_rgba(0,0,0,0.8),0_0_1px_rgba(255,255,255,0.1)] hover:border-white/20 transition-all duration-500">
          
          {/* View Mode Group - Iridescent Background */}
          <div className="flex items-center gap-1 px-1 border-r border-white/5 relative">
            <button
              onClick={() => setMode('original')}
                className={`p-2 rounded-xl transition-all relative group/btn ${
                  mode === 'original' 
                  ? 'text-blue-400' 
                  : 'text-gray-500 hover:text-gray-300'
              }`}
                title={t.viewer.source}
            >
                <div className={`absolute inset-0 bg-blue-500/10 rounded-xl blur-md transition-opacity duration-500 ${mode === 'original' ? 'opacity-100' : 'opacity-0'}`}></div>
                <Eye size={16} className="relative z-10" />
            </button>
            <button
              onClick={() => setMode('overlay')}
                className={`p-2 rounded-xl transition-all relative group/btn ${
                  mode === 'overlay' 
                  ? 'text-amber-400' 
                  : 'text-gray-500 hover:text-gray-300'
              }`}
                title={t.viewer.seg}
            >
                <div className={`absolute inset-0 bg-amber-500/10 rounded-xl blur-md transition-opacity duration-500 ${mode === 'overlay' ? 'opacity-100' : 'opacity-0'}`}></div>
                <Layers size={16} className="relative z-10" />
            </button>
            <button
              onClick={() => setMode('split')}
              className={`p-2 rounded-xl transition-all relative group/btn ${
                mode === 'split' 
                ? 'text-purple-400' 
                : 'text-gray-500 hover:text-gray-300'
              }`}
              title={t.viewer.contrast}
            >
              <div className={`absolute inset-0 bg-purple-500/10 rounded-xl blur-md transition-opacity duration-500 ${mode === 'split' ? 'opacity-100' : 'opacity-0'}`}></div>
              <Columns size={16} className="relative z-10" />
            </button>
            <button
              onClick={() => setMode('multi')}
              className={`p-2 rounded-xl transition-all relative group/btn ${
                mode === 'multi' 
                ? 'text-cyan-400' 
                : 'text-gray-500 hover:text-gray-300'
              }`}
              title={language === 'zh' ? '多图平铺' : 'Grid View'}
            >
              <div className={`absolute inset-0 bg-cyan-500/10 rounded-xl blur-md transition-opacity duration-500 ${mode === 'multi' ? 'opacity-100' : 'opacity-0'}`}></div>
              <LayoutGrid size={16} className="relative z-10" />
            </button>
            <button
              onClick={() => setMode('retrieval')}
              className={`p-2 rounded-xl transition-all relative group/btn ${
                mode === 'retrieval' 
                ? 'text-indigo-400' 
                : 'text-gray-500 hover:text-gray-300'
              }`}
              title={language === 'zh' ? '相似病例检索 (RAG)' : 'Case Retrieval (RAG)'}
            >
              <div className={`absolute inset-0 bg-indigo-500/10 rounded-xl blur-md transition-opacity duration-500 ${mode === 'retrieval' ? 'opacity-100' : 'opacity-0'}`}></div>
              <Search size={16} className="relative z-10" />
            </button>
            {patient?.video_urls && patient.video_urls.length > 0 && (
              <button
                onClick={() => setMode('video')}
                className={`p-2 rounded-xl transition-all relative group/btn ${
                  mode === 'video' 
                  ? 'text-rose-400' 
                  : 'text-gray-500 hover:text-gray-300'
                }`}
                title={language === 'zh' ? '动态视频分析' : 'Dynamic Video Analysis'}
              >
                <div className={`absolute inset-0 bg-rose-500/10 rounded-xl blur-md transition-opacity duration-500 ${mode === 'video' ? 'opacity-100' : 'opacity-0'}`}></div>
                <Video size={16} className="relative z-10" />
              </button>
            )}
          </div>

          {/* Tools Group */}
          <div className="flex items-center gap-1 px-1 border-r border-white/5">
            <button
              onClick={() => annotationBbox && setShowDetectionBox(prev => !prev)}
              disabled={!annotationBbox}
                className={`p-2 rounded-xl transition-all relative group/btn ${
                  !annotationBbox ? 'opacity-20 cursor-not-allowed' :
                  showDetectionBox ? 'text-emerald-400' : 'text-gray-500 hover:text-gray-300'
                }`}
                title={t.viewer.detect}
            >
                <div className={`absolute inset-0 bg-emerald-500/10 rounded-xl blur-md transition-opacity duration-500 ${showDetectionBox ? 'opacity-100' : 'opacity-0'}`}></div>
                <Scan size={16} className="relative z-10" />
            </button>
            <button
                onClick={toggleZoomToROI}
                disabled={!annotationBbox}
                className={`p-2 rounded-xl transition-all relative group/btn ${
                  !annotationBbox ? 'opacity-20 cursor-not-allowed' :
                  zoomToROI ? 'text-cyan-400' : 'text-gray-500 hover:text-gray-300'
              }`}
                title="ROI Zoom"
              >
                <div className={`absolute inset-0 bg-cyan-500/10 rounded-xl blur-md transition-opacity duration-500 ${zoomToROI ? 'opacity-100' : 'opacity-0'}`}></div>
                {zoomToROI ? <Minimize2 size={16} className="relative z-10" /> : <ZoomIn size={16} className="relative z-10" />}
            </button>
            <button 
              onClick={() => setIsMeasuring(!isMeasuring)}
              className={`p-2 rounded-xl transition-all relative group/btn ${
                isMeasuring ? 'text-amber-400' : 'text-gray-500 hover:text-gray-300'
              }`}
              title={language === 'zh' ? '测量' : 'Measure'}
            >
              <div className={`absolute inset-0 bg-amber-500/10 rounded-xl blur-md transition-opacity duration-500 ${isMeasuring ? 'opacity-100' : 'opacity-0'}`}></div>
              <Ruler size={16} className="relative z-10" />
            </button>
          </div>
          
          {/* Analysis Button - Enhanced Glow */}
          <button 
            onClick={() => onShowAnalysis?.()}
            disabled={!patient.json_url}
            className={`px-3 py-2 rounded-xl transition-all flex items-center justify-center relative overflow-hidden group/analysis ${
              patient.json_url
                ? 'bg-emerald-500 text-white shadow-[0_0_20px_rgba(16,185,129,0.4)] hover:shadow-[0_0_30px_rgba(16,185,129,0.6)] hover:scale-[1.02]'
                : 'bg-gray-800 text-gray-600 cursor-not-allowed'
            }`}
            title={language === 'zh' ? '智能分析' : 'AI Analysis'}
          >
            <div className="absolute inset-0 bg-linear-to-tr from-white/0 via-white/20 to-white/0 -translate-x-full group-hover/analysis:animate-shimmer"></div>
            <Brain size={16} className="relative z-10" />
          </button>

          <div className="w-px h-6 bg-white/5 mx-1"></div>

          {/* Export & Utility Group */}
          <div className="flex items-center gap-1">
            <button 
              onClick={async () => {
                if (!patient) return;
                try {
                  toast.loading(language === 'zh' ? '正在导出科研图片...' : 'Exporting publication image...', { id: 'export-pub' });
                  await exportImageForPublication('publication-export-area', patient, { scale: 4 });
                  toast.success(language === 'zh' ? '导出成功' : 'Export successful', { id: 'export-pub' });
                } catch (e) {
                  toast.error(language === 'zh' ? '导出失败' : 'Export failed', { id: 'export-pub' });
                }
              }}
              className="p-2 text-gray-500 hover:text-blue-400 hover:bg-blue-500/10 rounded-xl transition-all"
              title={language === 'zh' ? '导出科研图片' : 'Export for Publication'}
            >
               <FileImage size={16} />
            </button>

            <button 
              onClick={toggleFullscreen}
              className="p-2 text-gray-500 hover:text-white hover:bg-white/10 rounded-xl transition-all"
              title={language === 'zh' ? '全屏' : 'Fullscreen'}
            >
               <Maximize2 size={16} />
            </button>
          </div>
        </div>
      </div>
    </div>
  );
};
