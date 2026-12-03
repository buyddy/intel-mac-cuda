// TinyGPUCompat: a kext that lets a TinyGPU-protocol helper drive a GeForce RTX compute card on an Intel Hackintosh with VT-d on.
//
// Why it exists: TinyGPU's signed helper hands every system-memory buffer to its dext as an IOConnectCallStructMethod
// structure INPUT. XNU wraps that as an IOMemoryDescriptor with kIODirectionOut, wiring flags it
// kIOMemoryPreparedReadOnly, and dmaMap then asks the IOMMU for read-only access. Intel VT-d enforces that, so the GPU
// can read the buffers but every write it makes is dropped and GSP-RM never comes up.
//
// This driver wires the helper's buffers with kIODirectionInOut and maps them through the 3090's own IOMMU space, and
// otherwise offers what the TinyGPU dext offers: config space access, reset, and BAR mappings.
//
// Selectors (same numbering as the TinyGPU dext): 0 cfg read (off, size) -> value; 1 cfg write (off, size, value);
// 2 reset; 3 prepare DMA (task address, size) -> segment count, segment list [addr, len, ..., 0, 0] written to the
// start of the buffer itself. clientMemoryForType(0..5) maps BAR n.
//
// v1.3.0: adds validated setProperties(OSObject *) on TinyGPUCompatUserClient so an open client can publish
// "TinyGPU-*" properties and an optional "PerformanceStatistics" dictionary onto the TinyGPUCompat registry entry;
// all published keys are cleared automatically when that client closes.
// v1.3.1: TinyGPUNoFB sets IOPCIDevice "class-code" property to <00 00 12 00> in probe()/start() when 0x03xxxx or absent
// (switchable via boot-arg tgpuclass=0).
#include <IOKit/IOService.h>
#include <IOKit/IOUserClient.h>
#include <IOKit/IOLib.h>
#include <IOKit/IOMemoryDescriptor.h>
#include <IOKit/IODMACommand.h>
#include <IOKit/pci/IOPCIDevice.h>
#include <libkern/libkern.h>
#include <libkern/c++/OSArray.h>
#include <libkern/c++/OSBoolean.h>
#include <libkern/c++/OSCollectionIterator.h>
#include <libkern/c++/OSData.h>
#include <libkern/c++/OSDictionary.h>
#include <libkern/c++/OSNumber.h>
#include <libkern/c++/OSString.h>
#include <pexpert/pexpert.h>

#define LOG(fmt, ...) IOLog("TinyGPUCompat: " fmt "\n", ##__VA_ARGS__)

class TinyGPUCompatUserClient;

class TinyGPUCompat : public IOService {
  OSDeclareDefaultStructors(TinyGPUCompat)
  IOLock *fPropLock;
  TinyGPUCompatUserClient *fPropClient;
  OSArray *fPublishedKeys;

  static bool validateKey(const OSString *ks, bool requirePrefix, bool *isPerfOut);
  static bool validateDict(const OSDictionary *dict, unsigned depth, uint32_t *budget);
public:
  IOPCIDevice *pci;
  bool init(OSDictionary *dict = nullptr) override;
  bool start(IOService *provider) override;
  void stop(IOService *provider) override;
  void free() override;
  IOReturn publishProperties(TinyGPUCompatUserClient *client, OSDictionary *dict);
  void clearPublishedProperties(TinyGPUCompatUserClient *client);
};

OSDefineMetaClassAndStructors(TinyGPUCompat, IOService)

static const unsigned kMaxTopKeys   = 64;
static const unsigned kMaxSubKeys   = 32;
static const unsigned kMaxKeyLen    = 64;
static const unsigned kMaxStringLen = 256;
static const unsigned kMaxDataLen   = 1024;
static const unsigned kMaxDictDepth = 2;
static const uint32_t kMaxPropBytes = 16384;

bool TinyGPUCompat::init(OSDictionary *dict) {
  if (!IOService::init(dict)) return false;
  fPropClient = nullptr;
  fPublishedKeys = nullptr;
  fPropLock = IOLockAlloc();
  return fPropLock != nullptr;
}

bool TinyGPUCompat::start(IOService *provider) {
  if (!IOService::start(provider)) return false;
  pci = OSDynamicCast(IOPCIDevice, provider);
  if (!pci) return false;
  pci->setMemoryEnable(true);
  pci->setBusLeadEnable(true);
  registerService();
  LOG("attached to %s (vendor/device %08x)", provider->getName(), pci->configRead32(kIOPCIConfigVendorID));
  return true;
}

void TinyGPUCompat::stop(IOService *provider) {
  clearPublishedProperties(nullptr);
  IOService::stop(provider);
}

void TinyGPUCompat::free() {
  clearPublishedProperties(nullptr);
  if (fPropLock) { IOLockFree(fPropLock); fPropLock = nullptr; }
  IOService::free();
}

bool TinyGPUCompat::validateKey(const OSString *ks, bool requirePrefix, bool *isPerfOut) {
  if (!ks) return false;
  const char *k = ks->getCStringNoCopy();
  unsigned klen = ks->getLength();
  if (!k || klen == 0 || klen > kMaxKeyLen) return false;
  for (unsigned i = 0; i < klen; i++) {
    unsigned char c = (unsigned char)k[i];
    if (c < 0x20 || c > 0x7e) return false;
  }
  if (k[klen] != '\0') return false;
  bool isPerf = (klen == 21 && strcmp(k, "PerformanceStatistics") == 0);
  if (isPerfOut) *isPerfOut = isPerf;
  if (!requirePrefix) return true;
  if (isPerf) return true;
  return (klen > 8 && strncmp(k, "TinyGPU-", 8) == 0);
}

bool TinyGPUCompat::validateDict(const OSDictionary *dict, unsigned depth, uint32_t *budget) {
  if (!dict || depth >= kMaxDictDepth) return false;
  unsigned maxKeys = (depth == 0) ? kMaxTopKeys : kMaxSubKeys;
  if (dict->getCount() > maxKeys) return false;

  OSCollectionIterator *it = OSCollectionIterator::withCollection(dict);
  if (!it) return false;

  bool ok = true;
  while (OSObject *kobj = it->getNextObject()) {
    const OSString *ks = OSDynamicCast(OSString, kobj);
    bool isPerf = false;
    if (!validateKey(ks, depth == 0, &isPerf)) { ok = false; break; }

    *budget += ks->getLength() + 64;
    if (*budget > kMaxPropBytes) { ok = false; break; }

    OSObject *val = dict->getObject(ks);
    if (!val) { ok = false; break; }

    if (isPerf) {
      const OSDictionary *sub = OSDynamicCast(OSDictionary, val);
      if (!sub || !validateDict(sub, depth + 1, budget)) { ok = false; break; }
    } else if (OSDynamicCast(OSNumber, val)) {
      *budget += 16;
    } else if (OSDynamicCast(OSBoolean, val)) {
      *budget += 8;
    } else if (const OSString *sv = OSDynamicCast(OSString, val)) {
      unsigned slen = sv->getLength();
      if (slen > kMaxStringLen) { ok = false; break; }
      *budget += slen;
    } else if (const OSData *dv = OSDynamicCast(OSData, val)) {
      unsigned dlen = dv->getLength();
      if (dlen > kMaxDataLen) { ok = false; break; }
      *budget += dlen;
    } else if (const OSDictionary *sub = OSDynamicCast(OSDictionary, val)) {
      if (depth + 1 >= kMaxDictDepth || !validateDict(sub, depth + 1, budget)) { ok = false; break; }
    } else {
      ok = false;
      break;
    }
    if (*budget > kMaxPropBytes) { ok = false; break; }
  }

  it->release();
  return ok;
}

IOReturn TinyGPUCompat::publishProperties(TinyGPUCompatUserClient *client, OSDictionary *dict) {
  if (!client || !dict || !fPropLock) return kIOReturnBadArgument;
  uint32_t budget = 0;
  if (!validateDict(dict, 0, &budget)) return kIOReturnBadArgument;

  OSArray *newKeys = OSArray::withCapacity(dict->getCount() ? dict->getCount() : 1);
  if (!newKeys) return kIOReturnNoMemory;

  OSCollectionIterator *it = OSCollectionIterator::withCollection(dict);
  if (!it) { newKeys->release(); return kIOReturnNoMemory; }

  IOLockLock(fPropLock);
  if (isInactive()) {
    IOLockUnlock(fPropLock);
    it->release();
    newKeys->release();
    return kIOReturnNotAttached;
  }
  if (fPropClient != nullptr && fPropClient != client) {
    IOLockUnlock(fPropLock);
    it->release();
    newKeys->release();
    return kIOReturnBusy;
  }

  fPropClient = client;
  while (OSObject *kobj = it->getNextObject()) {
    OSString *ks = OSDynamicCast(OSString, kobj);
    if (!ks) continue;
    OSObject *val = dict->getObject(ks);
    if (val) {
      setProperty(ks->getCStringNoCopy(), val);
      newKeys->setObject(ks);
    }
  }
  if (fPublishedKeys) {
    for (unsigned i = 0; i < fPublishedKeys->getCount(); i++) {
      OSString *oldKs = OSDynamicCast(OSString, fPublishedKeys->getObject(i));
      if (oldKs && !dict->getObject(oldKs)) {
        removeProperty(oldKs->getCStringNoCopy());
      }
    }
    fPublishedKeys->release();
  }
  fPublishedKeys = newKeys;
  IOLockUnlock(fPropLock);

  it->release();
  return kIOReturnSuccess;
}

void TinyGPUCompat::clearPublishedProperties(TinyGPUCompatUserClient *client) {
  if (!fPropLock) return;
  IOLockLock(fPropLock);
  if (client == nullptr || fPropClient == client) {
    if (fPublishedKeys) {
      for (unsigned i = 0; i < fPublishedKeys->getCount(); i++) {
        OSString *ks = OSDynamicCast(OSString, fPublishedKeys->getObject(i));
        if (ks && ks->getCStringNoCopy()) {
          removeProperty(ks->getCStringNoCopy());
        }
      }
      fPublishedKeys->release();
      fPublishedKeys = nullptr;
    }
    fPropClient = nullptr;
  }
  IOLockUnlock(fPropLock);
}

enum { kSelReadCfg = 0, kSelWriteCfg = 1, kSelReset = 2, kSelPrepareDMA = 3 };
static const uint32_t kMaxDMA = 512;
struct DMAEntry { IOMemoryDescriptor *md; IODMACommand *cmd; };

class TinyGPUCompatUserClient : public IOUserClient {
  OSDeclareDefaultStructors(TinyGPUCompatUserClient)
  task_t fTask;
  TinyGPUCompat *fOwner;
  IOLock *fLock;
  DMAEntry fDMA[kMaxDMA];
  uint32_t fNumDMA;
  bool fClosed;

  IOReturn prepareDMA(IOExternalMethodArguments *a);
  void releaseDMA();
public:
  bool initWithTask(task_t owningTask, void *securityToken, UInt32 type, OSDictionary *properties) override;
  bool start(IOService *provider) override;
  void stop(IOService *provider) override;
  IOReturn clientClose() override;
  void free() override;
  IOReturn setProperties(OSObject *properties) override;
  IOReturn externalMethod(uint32_t selector, IOExternalMethodArguments *a, IOExternalMethodDispatch *dispatch,
                          OSObject *target, void *reference) override;
  IOReturn clientMemoryForType(UInt32 type, IOOptionBits *options, IOMemoryDescriptor **memory) override;
};

OSDefineMetaClassAndStructors(TinyGPUCompatUserClient, IOUserClient)

bool TinyGPUCompatUserClient::initWithTask(task_t owningTask, void *securityToken, UInt32 type, OSDictionary *properties) {
  if (!IOUserClient::initWithTask(owningTask, securityToken, type, properties)) return false;
  // only processes of a user logged in at this Mac (or root) may drive the GPU
  if (clientHasPrivilege(securityToken, kIOClientPrivilegeLocalUser) != kIOReturnSuccess &&
      clientHasPrivilege(securityToken, kIOClientPrivilegeAdministrator) != kIOReturnSuccess) {
    LOG("rejected a client that is neither a logged-in user nor root");
    return false;
  }
  fTask = owningTask;
  fOwner = nullptr;
  fNumDMA = 0;
  fClosed = false;
  bzero(fDMA, sizeof(fDMA));
  fLock = IOLockAlloc();
  setProperty("IOUserClientEntitlements", kOSBooleanFalse);
  return fLock != nullptr;
}

bool TinyGPUCompatUserClient::start(IOService *provider) {
  if (!IOUserClient::start(provider)) return false;
  fOwner = OSDynamicCast(TinyGPUCompat, provider);
  return fOwner != nullptr;
}

void TinyGPUCompatUserClient::stop(IOService *provider) {
  if (fLock) {
    IOLockLock(fLock);
    fClosed = true;
    if (fOwner) {
      fOwner->clearPublishedProperties(this);
      fOwner = nullptr;
    }
    IOLockUnlock(fLock);
  }
  IOUserClient::stop(provider);
}

void TinyGPUCompatUserClient::releaseDMA() {
  if (!fLock) return;
  IOLockLock(fLock);
  for (uint32_t i = 0; i < fNumDMA; i++) {
    if (fDMA[i].cmd) { fDMA[i].cmd->clearMemoryDescriptor(); fDMA[i].cmd->release(); }
    if (fDMA[i].md) { fDMA[i].md->complete(); fDMA[i].md->release(); }
    fDMA[i] = {nullptr, nullptr};
  }
  fNumDMA = 0;
  IOLockUnlock(fLock);
}

IOReturn TinyGPUCompatUserClient::clientClose() {
  if (fLock) {
    IOLockLock(fLock);
    fClosed = true;
    if (fOwner) fOwner->clearPublishedProperties(this);
    IOLockUnlock(fLock);
  }
  releaseDMA();
  terminate();
  return kIOReturnSuccess;
}

void TinyGPUCompatUserClient::free() {
  releaseDMA();
  fOwner = nullptr;
  if (fLock) { IOLockFree(fLock); fLock = nullptr; }
  IOUserClient::free();
}

IOReturn TinyGPUCompatUserClient::setProperties(OSObject *properties) {
  if (!fLock) return kIOReturnNotAttached;
  OSDictionary *dict = OSDynamicCast(OSDictionary, properties);
  if (!dict) return kIOReturnBadArgument;
  IOLockLock(fLock);
  if (isInactive() || fClosed || !fOwner || !fOwner->pci) {
    IOLockUnlock(fLock);
    return kIOReturnNotAttached;
  }
  IOReturn r = fOwner->publishProperties(this, dict);
  IOLockUnlock(fLock);
  return r;
}

IOReturn TinyGPUCompatUserClient::prepareDMA(IOExternalMethodArguments *a) {
  if (a->scalarInputCount != 2 || a->scalarOutputCount < 1) return kIOReturnBadArgument;
  mach_vm_address_t addr = a->scalarInput[0];
  mach_vm_size_t size = a->scalarInput[1];
  if (!addr || size < 0x1000 || (addr & 0xfff) || (size & 0xfff)) return kIOReturnBadArgument;

  IOLockLock(fLock);
  if (fNumDMA >= kMaxDMA) { IOLockUnlock(fLock); return kIOReturnNoResources; }

  // the whole point: InOut, so the IOMMU mapping lets the GPU write as well as read
  IOMemoryDescriptor *md = IOMemoryDescriptor::withAddressRange(addr, size, kIODirectionInOut, fTask);
  if (!md) { IOLockUnlock(fLock); return kIOReturnNoMemory; }
  IOReturn r = md->prepare(kIODirectionInOut);
  if (r != kIOReturnSuccess) { md->release(); IOLockUnlock(fLock); LOG("prepare failed %x", r); return r; }

  // Passing the PCI device where the mapper goes makes IODMACommand map into that device's own IOMMU space
  // (IODMACommand::initWithSpecification treats a non-IOMapper object there as the device).
  IODMACommand *cmd = IODMACommand::withSpecification(kIODMACommandOutputHost64, 40, 0, IODMACommand::kMapped, 0, 1,
                                                      (IOMapper *)(IOService *)fOwner->pci, nullptr);
  if (!cmd) { md->complete(); md->release(); IOLockUnlock(fLock); return kIOReturnNoMemory; }
  r = cmd->setMemoryDescriptor(md, true);
  if (r != kIOReturnSuccess) { cmd->release(); md->complete(); md->release(); IOLockUnlock(fLock); LOG("setMemoryDescriptor failed %x", r); return r; }

  // collect segments and write them as [addr, len, ..., 0, 0] at the start of the buffer itself
  const uint64_t maxSegs = (size / 16 - 1) < 16383 ? (size / 16 - 1) : 16383;
  uint64_t *list = (uint64_t *)IOMalloc((size_t)((maxSegs + 1) * 16));
  if (!list) { cmd->clearMemoryDescriptor(); cmd->release(); md->complete(); md->release(); IOLockUnlock(fLock); return kIOReturnNoMemory; }
  UInt64 offset = 0;
  uint64_t n = 0;
  while (offset < size && n < maxSegs) {
    IODMACommand::Segment64 segs[32];
    UInt32 num = 32;
    r = cmd->gen64IOVMSegments(&offset, segs, &num);
    if (r != kIOReturnSuccess || num == 0) break;
    for (UInt32 i = 0; i < num && n < maxSegs; i++, n++) { list[n * 2] = segs[i].fIOVMAddr; list[n * 2 + 1] = segs[i].fLength; }
  }
  list[n * 2] = 0; list[n * 2 + 1] = 0;
  if (r != kIOReturnSuccess || offset < size) {
    LOG("segment generation stopped at %llu of %llu bytes (r=%x, n=%llu)", offset, (uint64_t)size, r, n);
    IOFree(list, (size_t)((maxSegs + 1) * 16));
    cmd->clearMemoryDescriptor(); cmd->release(); md->complete(); md->release();
    IOLockUnlock(fLock);
    return r != kIOReturnSuccess ? r : kIOReturnOverrun;
  }
  md->writeBytes(0, list, (IOByteCount)((n + 1) * 16));
  IOFree(list, (size_t)((maxSegs + 1) * 16));

  fDMA[fNumDMA++] = {md, cmd};
  IOLockUnlock(fLock);
  a->scalarOutput[0] = n;
  a->scalarOutputCount = 1;
  return kIOReturnSuccess;
}

IOReturn TinyGPUCompatUserClient::externalMethod(uint32_t selector, IOExternalMethodArguments *a,
                                                 IOExternalMethodDispatch *, OSObject *, void *) {
  if (!fOwner || !fOwner->pci) return kIOReturnNotAttached;
  IOPCIDevice *pci = fOwner->pci;
  switch (selector) {
  case kSelReadCfg: {
    if (a->scalarInputCount != 2 || a->scalarOutputCount < 1) return kIOReturnBadArgument;
    uint32_t off = (uint32_t)a->scalarInput[0], sz = (uint32_t)a->scalarInput[1];
    if (off >= 0x1000 || off + sz > 0x1000) return kIOReturnBadArgument;
    uint64_t v;
    if (sz == 1) v = pci->extendedConfigRead8(off);
    else if (sz == 2) v = pci->extendedConfigRead16(off);
    else if (sz == 4) v = pci->extendedConfigRead32(off);
    else return kIOReturnBadArgument;
    a->scalarOutput[0] = v;
    a->scalarOutputCount = 1;
    return kIOReturnSuccess;
  }
  case kSelWriteCfg: {
    if (a->scalarInputCount != 3) return kIOReturnBadArgument;
    uint32_t off = (uint32_t)a->scalarInput[0], sz = (uint32_t)a->scalarInput[1], v = (uint32_t)a->scalarInput[2];
    if (off >= 0x1000 || off + sz > 0x1000) return kIOReturnBadArgument;
    if (sz == 1) pci->extendedConfigWrite8(off, (uint8_t)v);
    else if (sz == 2) pci->extendedConfigWrite16(off, (uint16_t)v);
    else if (sz == 4) pci->extendedConfigWrite32(off, v);
    else return kIOReturnBadArgument;
    return kIOReturnSuccess;
  }
  case kSelReset: {
    IOReturn r = pci->reset(kIOPCIDeviceResetTypeFunctionReset);
    if (r != kIOReturnSuccess) r = pci->reset(kIOPCIDeviceResetTypeHotReset);
    LOG("reset -> %x", r);
    return r;
  }
  case kSelPrepareDMA:
    return prepareDMA(a);
  }
  return kIOReturnUnsupported;
}

IOReturn TinyGPUCompatUserClient::clientMemoryForType(UInt32 type, IOOptionBits *options, IOMemoryDescriptor **memory) {
  if (!fOwner || !fOwner->pci) return kIOReturnNotAttached;
  if (type >= 6) return kIOReturnBadArgument;
  IODeviceMemory *mem = fOwner->pci->getDeviceMemoryWithRegister((UInt8)(kIOPCIConfigBaseAddress0 + 4 * type));
  if (!mem) return kIOReturnNoDevice;
  mem->retain();
  *memory = mem;
  *options = kIOMapInhibitCache;
  return kIOReturnSuccess;
}

// ---------------------------------------------------------------------------------------------------------------
// TinyGPUNoFB (merged in from the separate TinyGPUNoFB kext): a second, passive personality on the same 3090.
// It claims the IOFramebuffer match category so Apple's IONDRVFramebuffer (and AGPM under it) does not attach --
// that half-driven framebuffer broke sleep/wake -- and drops the card's "display" identity (name/IOName,
// pciclass,030000 in compatible -> pciclass,120000, and class-code property -> <00 00 12 00> when display/absent).
// It must be a separate class instance because one driver object can only occupy one match category.

class TinyGPUNoFB : public IOService {
  OSDeclareDefaultStructors(TinyGPUNoFB)
  bool fBeforeRecorded;
  bool fHasBefore;
  bool fBeforePresent;
  uint32_t fBeforeClass;

  static bool shouldOverrideClassCode();
  static bool readClassCode(IOService *provider, uint32_t *out, bool *isPresentOut);
  static void formatClassCode(bool hasCode, bool isPresent, uint32_t val, char *buf, size_t len);
  void relabel(IOService *provider, bool setClassCode);
public:
  bool init(OSDictionary *dict = nullptr) override;
  IOService *probe(IOService *provider, SInt32 *score) override;
  bool start(IOService *provider) override;
};

OSDefineMetaClassAndStructors(TinyGPUNoFB, IOService)

bool TinyGPUNoFB::init(OSDictionary *dict) {
  if (!IOService::init(dict)) return false;
  fBeforeRecorded = false;
  fHasBefore = false;
  fBeforePresent = false;
  fBeforeClass = 0;
  return true;
}

bool TinyGPUNoFB::shouldOverrideClassCode() {
  uint32_t v = 1;
  if (PE_parse_boot_argn("tgpuclass", &v, sizeof(v))) {
    return v != 0;
  }
  return true;
}

bool TinyGPUNoFB::readClassCode(IOService *provider, uint32_t *out, bool *isPresentOut) {
  if (!provider) {
    if (isPresentOut) *isPresentOut = false;
    return false;
  }
  OSObject *prop = provider->getProperty("class-code");
  if (isPresentOut) *isPresentOut = (prop != nullptr);
  OSData *cc = OSDynamicCast(OSData, prop);
  if (!cc || cc->getLength() < 3) return false;
  const uint8_t *b = (const uint8_t *)cc->getBytesNoCopy();
  if (!b) return false;
  uint32_t v = (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16);
  if (cc->getLength() >= 4) v |= ((uint32_t)b[3] << 24);
  if (out) *out = v;
  return true;
}

void TinyGPUNoFB::formatClassCode(bool hasCode, bool isPresent, uint32_t val, char *buf, size_t len) {
  if (hasCode) snprintf(buf, len, "0x%06x", val);
  else if (!isPresent) snprintf(buf, len, "absent");
  else snprintf(buf, len, "invalid");
}

void TinyGPUNoFB::relabel(IOService *provider, bool setClassCode) {
  if (!provider) return;
  if (!fBeforeRecorded) {
    fHasBefore = readClassCode(provider, &fBeforeClass, &fBeforePresent);
    fBeforeRecorded = true;
  }

  // v1.3.1: set IOPCIDevice "class-code" property to <00 00 12 00> (same LE OSData encoding as OpenCore
  // DeviceProperties) only when it is 0x03xxxx (display) or absent; never write PCI config space itself.
  if (setClassCode) {
    uint32_t cur = 0;
    bool curPresent = false;
    bool hasCur = readClassCode(provider, &cur, &curPresent);
    if (!curPresent || (hasCur && (cur >> 16) == 0x03U)) {
      static const uint8_t kAccelClassCode[4] = { 0x00, 0x00, 0x12, 0x00 };
      OSData *cc = OSData::withBytes(kAccelClassCode, sizeof(kAccelClassCode));
      if (cc) {
        provider->setProperty("class-code", cc);
        cc->release();
      }
    }
  }

  // v1.2: also drop the "display" identity, which macOS derives from the real config-space class and which
  // Apple's GPU wrangler apparently still uses (it waits 60 s at boot for a framebuffer the 3090 never publishes).
  static const char kName[] = "3d-controller";
  OSData *n = OSData::withBytes(kName, sizeof(kName));          // "name" is NUL-terminated OSData
  if (n) { provider->setProperty("name", n); n->release(); }
  provider->setProperty("IOName", kName);                       // IOName is an OSString

  // rewrite "compatible", replacing "pciclass,030000" with "pciclass,120000"
  OSData *compat = OSDynamicCast(OSData, provider->getProperty("compatible"));
  if (compat && compat->getLength() > 0 && compat->getLength() < 512) {
    char in[512], out[600];
    unsigned len = compat->getLength(), o = 0;
    memcpy(in, compat->getBytesNoCopy(), len);
    for (unsigned i = 0; i < len; ) {
      const char *s = in + i;
      unsigned sl = 0; while (i + sl < len && s[sl]) sl++;
      const char *r = (sl == 15 && !strncmp(s, "pciclass,030000", 15)) ? "pciclass,120000" : s;
      unsigned rl = (r == s) ? sl : 15;
      if (o + rl + 1 > sizeof(out)) break;
      memcpy(out + o, r, rl); o += rl; out[o++] = 0;
      i += sl + 1;
    }
    OSData *c = OSData::withBytes(out, o);
    if (c) { provider->setProperty("compatible", c); c->release(); }
  }
}

IOService *TinyGPUNoFB::probe(IOService *provider, SInt32 *score) {
  relabel(provider, shouldOverrideClassCode());
  return IOService::probe(provider, score);
}

bool TinyGPUNoFB::start(IOService *provider) {
  if (!IOService::start(provider)) return false;
  bool enableClass = shouldOverrideClassCode();
  relabel(provider, enableClass);

  uint32_t afterClass = 0;
  bool afterPresent = false;
  bool hasAfter = readClassCode(provider, &afterClass, &afterPresent);
  char beforeBuf[16], afterBuf[16];
  formatClassCode(fHasBefore, fBeforePresent, fBeforeClass, beforeBuf, sizeof(beforeBuf));
  formatClassCode(hasAfter, afterPresent, afterClass, afterBuf, sizeof(afterBuf));
  const char *state = !enableClass ? "disabled (tgpuclass=0)"
                    : (fHasBefore == hasAfter && fBeforePresent == afterPresent &&
                       (!fHasBefore || fBeforeClass == afterClass)) ? "unchanged"
                    : "set";
  LOG("NoFB: class-code %s -> %s (%s)", beforeBuf, afterBuf, state);
  LOG("NoFB: holding IOFramebuffer match category on %s, name 3d-controller, compatible pciclass,120000", provider ? provider->getName() : "?");
  return true;
}
