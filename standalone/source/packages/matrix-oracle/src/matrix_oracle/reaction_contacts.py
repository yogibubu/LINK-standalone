"""Reaction contacts from frozen ORACLE chemistry, without geometric filtering.

Reaction intent selects chemical families, not pivot positions. Hydrogen
abstraction is one adapter; consumers use the generic contact-set record.
"""
from dataclasses import dataclass
import hashlib
import json
import math

from matrix_chem import ContactEndpoint


@dataclass(frozen=True)
class ReactionContact:
    contact_id: str
    endpoint_a: ContactEndpoint
    endpoint_b: ContactEndpoint
    channel_id: str
    symmetry_orbit_id: str
    primitive_candidate_ids: tuple[str, ...]
    provider: str
    provenance: str
    distance_scale: float = 1.0

    def __post_init__(self):
        if not math.isfinite(self.distance_scale) or self.distance_scale <= 0:
            raise ValueError('positive finite frozen contact distance scale required')


@dataclass(frozen=True)
class OracleReactionContacts:
    topology_hash: str
    reference_geometry_sha256: str
    contacts: tuple[ReactionContact, ...]
    schema: str = 'matrix.oracle.reaction_contacts.v1'


def hydrogen_abstraction_contacts(contract, *, abstractor_fragment_id,
                                 abstractor_atomic_numbers, donor_channels):
    """Enumerate X--H bonds and attacking sites from a stored primary graph.

    ``donor_channels`` maps donor atomic numbers to channel labels, e.g.
    {6: 'CH', 8: 'OH'}. Every H bound to an admitted donor in another fragment
    is retained, including distant and symmetry-related H atoms. Abstractor
    sites are all atoms of the declared element(s) in the declared fragment;
    no radical center is guessed from bond lengths or hydrogen-bond geometry.
    """
    topology = contract.primary_topology
    channels = {int(z): str(label).strip() for z, label in donor_channels.items()}
    attacking_z = tuple(abstractor_atomic_numbers)
    if (not channels or any(z < 1 or not label for z, label in channels.items())
            or not attacking_z or any(not isinstance(z, int) or z <= 0 for z in attacking_z)):
        raise ValueError('declared donor channels and abstractor elements required')
    fragments = {f.fragment_id: tuple(f.atoms) for f in topology.fragments}
    if abstractor_fragment_id not in fragments:
        raise ValueError('abstractor fragment is absent from the frozen ORACLE topology')
    abstractor_fragment = set(fragments[abstractor_fragment_id])
    numbers = topology.atomic_numbers
    attackers = [a for a in sorted(abstractor_fragment) if numbers[a-1] in attacking_z]
    if not attackers:
        raise ValueError('declared abstractor elements have no sites in their fragment')
    adjacency = {a: set() for a in range(1, topology.natoms+1)}
    for left, right in topology.bonds:
        adjacency[left].add(right); adjacency[right].add(left)
    primitives = {}
    for p in contract.primitive_candidates:
        if p.function == 'R' and len(p.atoms) == 2:
            primitives.setdefault(frozenset(p.atoms), []).append(p.candidate_id)
    permutations = topology.symmetry_permutations or (tuple(range(1, topology.natoms+1)),)
    contacts = []
    for hydrogen in range(1, topology.natoms+1):
        if hydrogen in abstractor_fragment or numbers[hydrogen-1] != 1:
            continue
        parents = list(adjacency[hydrogen])
        admitted = [a for a in parents if numbers[a-1] in channels]
        if not admitted:
            continue
        if len(parents) != 1:
            raise ValueError('shared hydrogen requires an explicit reaction model, not single-bond abstraction')
        parent = admitted[0]
        ids = tuple(primitives.get(frozenset((parent, hydrogen)), ()))
        if not ids:
            raise ValueError('donor X-H bond has no frozen ORACLE primitive')
        for attacker in attackers:
            orbit = []
            for perm in permutations:
                ap, hp, pp = perm[attacker-1], perm[hydrogen-1], perm[parent-1]
                if (ap not in attackers or hp in abstractor_fragment
                        or channels.get(numbers[pp-1]) != channels[numbers[parent-1]]):
                    raise ValueError('reaction intent splits a stored molecular-symmetry orbit')
                orbit.append((ap, hp))
            orbit_id = hashlib.sha256(json.dumps(sorted(set(orbit))).encode()).hexdigest()[:16]
            contacts.append(ReactionContact(
                contact_id=f'ABSTRACTION:{attacker:06d}:{hydrogen:06d}',
                endpoint_a=ContactEndpoint('ATOM', str(hydrogen)),
                endpoint_b=ContactEndpoint('ATOM', str(attacker)),
                channel_id=channels[numbers[parent-1]], symmetry_orbit_id='REACTION:'+orbit_id,
                primitive_candidate_ids=ids, provider='ORACLE_FROZEN_XH_ABSTRACTION',
                provenance=f'frozen donor bond {parent}-{hydrogen}; declared abstractor family; no distance or H-bond filter'))
    if not contacts:
        raise ValueError('no admitted interfragment hydrogen-abstraction contacts')
    return OracleReactionContacts(topology.topology_hash, contract.reference_geometry_sha256,
                                 tuple(sorted(contacts, key=lambda c: c.contact_id)))


def reaction_contacts_from_request(contract, request):
    """Public reaction-intent adapter; new reactions add providers, not pivot input."""
    if request.get('kind') == 'oracle-contacts':
        return contacts_from_oracle_channels(contract,
            channel_by_contact=request['channel_by_contact'],
            distance_scales=request.get('distance_scales'))
    if request.get('kind') != 'hydrogen-abstraction':
        raise ValueError('unsupported ORACLE reaction-contact provider')
    return hydrogen_abstraction_contacts(contract,
        abstractor_fragment_id=request['abstractor_fragment_id'],
        abstractor_atomic_numbers=request['abstractor_atomic_numbers'],
        donor_channels=request['donor_channels'])


def contacts_from_oracle_channels(contract, *, channel_by_contact, distance_scales=None):
    """Group any frozen interfragment contacts, including structural sites.

    All interfragment contacts must be assigned exactly once. Distances,
    endpoints, primitives and symmetry are the existing ORACLE records.
    """
    contacts = tuple(c for c in contract.auxiliary_contacts if len(set(c.fragment_ids)) > 1)
    ids = {c.contact_id for c in contacts}
    if not ids or set(channel_by_contact) != ids:
        raise ValueError('channel assignment must cover all frozen interfragment contacts exactly once')
    scales = distance_scales or {}
    if not set(scales) <= ids:
        raise ValueError('normalization contains an unknown ORACLE contact identifier')
    result = tuple(ReactionContact(c.contact_id, c.endpoint_a, c.endpoint_b,
        channel_by_contact[c.contact_id], c.symmetry_orbit_id, c.primitive_candidate_ids,
        c.provider, c.provenance, scales.get(c.contact_id, 1.)) for c in contacts)
    return OracleReactionContacts(contract.primary_topology.topology_hash,
        contract.reference_geometry_sha256, result)
