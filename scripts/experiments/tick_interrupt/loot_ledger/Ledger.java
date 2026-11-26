package aimc.loot;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.lang.reflect.Method;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/** Source attribution for the objects a client can see. One instance per server JVM. */
public final class Ledger {
    private static final Map<Object, Target> tracked = new IdentityHashMap<>();
    private static final Map<Object, Drop> items = new IdentityHashMap<>();
    private static final Map<String, Target> registered = new LinkedHashMap<>();
    private static final Map<String, String> itemSources = new LinkedHashMap<>();
    private static final ThreadLocal<List<Target>> dying = ThreadLocal.withInitial(ArrayList::new);
    private static Path snapshot;
    private static int revision;
    private static boolean dirty;
    private static Game game;

    private static final class Target {
        final String id;
        Target(String id) { this.id=id; }
        boolean dead;
        final Set<String> killedBy = new LinkedHashSet<>();
        final Map<String,Integer> dropped = new LinkedHashMap<>();
        final Map<String,Map<String,Integer>> picked = new LinkedHashMap<>();
        Map<String,Object> fields() {
            return Map.of("dead",dead,"killed_by",killedBy,"dropped",dropped,"picked",picked);
        }
    }
    private record Drop(Target target, String item) {}

    /** These public members are from the version-locked vanilla game, loaded by Mojang's class loader. */
    private static final class Game {
        final Method tags, uuid, name, stack, count, item, key;
        final Object registry;
        final Class<?> itemEntity;
        Game(ClassLoader loader) throws ReflectiveOperationException {
            Class<?> entity=loader.loadClass("blv");
            tags=entity.getMethod("ak"); uuid=entity.getMethod("cw"); name=entity.getMethod("cy");
            itemEntity=loader.loadClass("cbu");
            stack=itemEntity.getMethod("q");
            Class<?> itemStack=loader.loadClass("cmy");
            count=itemStack.getMethod("L"); item=itemStack.getMethod("d");
            registry=loader.loadClass("kd").getField("h").get(null);
            key=loader.loadClass("it").getMethod("b",Object.class);
        }
    }

    public static void open(Path destination) {
        snapshot=destination;
        dirty=true;
        flush();
    }
    public static void added(boolean accepted,Object entity) {
        if (!accepted) return;
        try {
            if (game==null) game=new Game(entity.getClass().getClassLoader());
            if (((Set<?>)game.tags.invoke(entity)).contains("aimc_loot_target")) {
                String id=game.uuid.invoke(entity).toString();
                tracked.put(entity,registered.computeIfAbsent(id,Target::new));
                dirty=true;
                flush();  // The controller may check registration immediately following /summon.
            }
            List<Target> stack=dying.get();
            Target target=stack.isEmpty()?null:stack.get(stack.size()-1);
            if (target==null || !game.itemEntity.isInstance(entity)) return;
            Object itemStack=game.stack.invoke(entity);
            int n=(int)game.count.invoke(itemStack);
            String name=game.key.invoke(game.registry,game.item.invoke(itemStack)).toString();
            if (name.startsWith("minecraft:")) name=name.substring("minecraft:".length());
            if (n>0) {
                items.put(entity,new Drop(target,name));
                itemSources.put(game.uuid.invoke(entity).toString(),target.id);
                target.dropped.merge(name,n,Integer::sum);
                dirty=true;
            }
        } catch (ReflectiveOperationException e) { throw new IllegalStateException("Vanilla loot hook",e); }
    }
    public static void death(Object entity) {
        Target t=tracked.get(entity);
        if (t!=null && !t.dead) { t.dead=true; dirty=true; flush(); }
    }
    public static void beginDrops(Object entity) { dying.get().add(tracked.get(entity)); }
    public static void endDrops() {
        List<Target> stack=dying.get();
        stack.remove(stack.size()-1);
        if (dirty) flush();
    }
    public static void credited(Object player,Object entity) {
        Target t=tracked.get(entity);
        if (t==null) return;
        try {
            if (t.killedBy.add((String)game.name.invoke(player))) { dirty=true; flush(); }
        } catch (ReflectiveOperationException e) { throw new IllegalStateException(e); }
    }
    public static boolean mayMerge(boolean vanilla,Object a,Object b) {
        if (!vanilla) return false;
        Drop x=items.get(a), y=items.get(b);
        return x==null ? y==null : y!=null && x.target()==y.target();
    }
    public static void pickup(Object entity,Object player,Object itemStack,int before) {
        Drop drop=items.get(entity);
        if (drop==null) return;
        try {
            int picked=before-(int)game.count.invoke(itemStack);
            if (picked<=0) return;
            String who=(String)game.name.invoke(player);
            drop.target().picked.computeIfAbsent(who,unused->new LinkedHashMap<>()).merge(drop.item(),picked,Integer::sum);
            dirty=true;
            flush();
        } catch (ReflectiveOperationException e) { throw new IllegalStateException(e); }
    }

    private static String json(Object value) {
        if (value instanceof String s) return "\""+s.replace("\\","\\\\").replace("\"","\\\"")+"\"";
        if (value instanceof Map<?,?> map) {
            List<String> fields=new ArrayList<>();
            map.forEach((k,v)->fields.add(json(k)+":"+json(v)));
            return "{"+String.join(",",fields)+"}";
        }
        if (value instanceof Set<?> set) {
            List<String> rows=new ArrayList<>();
            set.forEach(v->rows.add(json(v)));
            return "["+String.join(",",rows)+"]";
        }
        return String.valueOf(value);
    }
    public static void flush() {
        if (!dirty) return;
        Map<String,Object> targets=new LinkedHashMap<>();
        registered.forEach((key,value)->targets.put(key,value.fields()));
        String body=json(Map.of("schema",1,"revision",++revision,"targets",targets,"item_sources",itemSources));
        try {
            Path tmp=snapshot.resolveSibling(snapshot.getFileName()+".tmp");
            Files.writeString(tmp,body);
            Files.move(tmp,snapshot,StandardCopyOption.ATOMIC_MOVE,StandardCopyOption.REPLACE_EXISTING);
            dirty=false;
        } catch(IOException e) { throw new UncheckedIOException(e); }
    }
}
